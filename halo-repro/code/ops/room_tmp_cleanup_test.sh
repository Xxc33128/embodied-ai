set -u
# Test of ops/room_tmp_cleanup.sh on a fake tree (2026-12-21): the script must delete only a stale, unused Blender
# temporary directory and the work directory of an ended shard whose last run failed, and leave every other case.
#   scp ops/room_tmp_cleanup.sh gpu:/tmp/room_tmp_cleanup.sh; ssh <GPU-A> 'bash -s' < ops/room_tmp_cleanup_test.sh
# Run on a T4 host as root, with its copy of the script at /tmp/room_tmp_cleanup.sh; the fake tree is under /tmp and
# the script's files go under it (ROOM_TMP_CLEANUP_TEST_ROOT), so nothing of the room line is touched. The last line
# is ROOM-CLEANUP-TEST-OK when every case came out as expected. The helper processes are this script's own and are
# stopped at the end. Standard input of the block is closed; every call of the script is bounded.
# The first run failed four ways (2026-12-21 09:56): three were mistakes of this test (one "old" call was given two
# directories and touched only the first, so the new directory was old too; a file a helper was to hold open did not
# exist; -e is false for a link whose target is gone), one was the script's: find with -mindepth 1 never looked at a
# process's cwd link, which is the starting point itself. The test then passed while the script compared its floor in
# GB with free space in bytes (the case "room enough" passed for that reason and nothing lay below the floor): the
# two floors are now taken from this host's free space, one above it and one below.
{
S=/tmp/room_tmp_cleanup.sh
R=/tmp/rtc_test_20261221
export ROOM_TMP_CLEANUP_TEST_ROOT=$R ROOM_TMP_CLEANUP_BIG=2000000 ROOM_TMP_CLEANUP_IDLE_MIN=30
T=$R/scene_gen_tmp; O=$R/scene_gen_single; D=$R/diag
rm -rf "$R"; mkdir -p $T $O $D
old() { find "$1" -exec touch -t 202012210000 {} + ; }      # one directory at a time
big() { head -c 3000000 /dev/zero > "$1"; }
mkdir $T/blender_a $T/blender_b $T/notblender_x $T/blender_u $T/blender_c
for x in blender_a blender_b notblender_x blender_u blender_c; do big $T/$x/f; done
ln -s $T/blender_a $T/blender_link
for k in 098 100 101 102 103 104 105 154; do mkdir -p $O/shard_$k/work/gen; big $O/shard_$k/work/gen/big; done
head -c 1000000 /dev/zero > $O/shard_101/work/gen/big
big $O/shard_102/work/x_open
for x in blender_a notblender_x blender_u blender_c; do old $T/$x; done      # blender_b stays new
old $O
big $O/shard_103/work/gen/fresh
echo "[23:47:31 +4s] === shard 98 complete: ok=0 failed=2, 0 min ===" > $D/scene_gen_shard98_1220_2347.log
echo "[23:45:17 +36837s] === shard 98 complete: ok=2 failed=2, 613 min ===" > $D/scene_gen_shard98_1215_1331.log
echo "[13:02:05 +0s] === shard 160 complete: ok=4 failed=0, 800 min ===" > $D/scene_gen_shard100_1220_1331.log
for k in 101 102 103 105 154; do echo "[11:12:19 +4s] === shard $k complete: ok=0 failed=1, 0 min ===" > $D/scene_gen_shard${k#0}_1220_1112.log; done
sleep 400 9<$T/blender_u/f & U=$!                       # holds a file under blender_u open
( cd $T/blender_c && exec sleep 400 ) & C=$!            # stands in blender_c
sleep 400 9<$O/shard_102/work/x_open & X=$!             # holds a file under shard 102 open
env SHARD_IDX=105 bash -c 'exec -a run_shard.sh sleep 400' & P=$!      # a run_shard.sh of shard 105
sleep 1
fail=0
echo "== $(hostname -s) $(date '+%F %T'): fake tree at $R; real shards running here: $(for p in $(pgrep -f 'run_stage\.sh|run_shard\.sh'); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null; done | grep -o 'SHARD_IDX=[0-9]*' | sort -u | tr '\n' ' ')"
echo "-- once force dry:"
timeout 120 bash $S once force dry; echo "   (exit $?)"
[ -e $D/room_tmp_cleanup.log ] && echo "FAIL: the dry run wrote to the log" || echo "   dry run left no log: ok"
fg=$(( $(df -B1 --output=avail /data | tail -n 1) / 1000000000 ))       # the floors below follow this host's room
if [ "$fg" -gt 6 ]; then
  echo "-- not forced, floor $((fg - 5)) GB (room enough):"
  out=$(timeout 60 bash $S once $((fg - 5))); echo "   printed: ${out:-nothing}"
  [ -z "$out" ] || { echo "FAIL: a pass with room enough did something"; fail=1; }
  [ -e $D/room_tmp_cleanup.log ] && { echo "FAIL: a pass with room enough wrote to the log"; fail=1; } || echo "   nothing written: ok"
  [ -e $T/blender_a ] || { echo "FAIL: something was deleted with room enough"; fail=1; }
else echo "(less than 6 GB free here: the case with room enough was not run)"; fi
echo "-- not forced, dry, floor $((fg + 5)) GB (below the floor):"
out=$(timeout 120 bash $S once $((fg + 5)) dry | tail -n 1); echo "   last line: $out"
case "$out" in *"pass (dry) end:"*) echo "   the pass ran: ok";; *) echo "FAIL: the pass did not run below the floor"; fail=1;; esac
[ -e $T/blender_a ] || { echo "FAIL: the dry pass deleted something"; fail=1; }
[ -e $D/room_tmp_cleanup.log ] && { echo "FAIL: a dry pass wrote to the log"; fail=1; }
echo "-- once force:"
timeout 120 bash $S once force; echo "   (exit $?)"
for p in $T/blender_a $O/shard_098/work/gen; do [ -e $p ] && { echo "FAIL: still there: $p"; fail=1; }; done
for p in blender_b notblender_x blender_u blender_c; do [ -e $T/$p ] || { echo "FAIL: gone: $T/$p"; fail=1; }; done
[ -L $T/blender_link ] || { echo "FAIL: the link is gone"; fail=1; }
for k in 100 101 102 103 104 105 154; do [ -e $O/shard_$k/work/gen/big ] || { echo "FAIL: gone: shard_$k/work/gen"; fail=1; }; done
echo "deleted lines in the log: $(grep -c ' deleted ' $D/room_tmp_cleanup.log); left alone: $(grep -c 'left alone' $D/room_tmp_cleanup.log)"
grep -q 'pass end: 2 item(s)' $D/room_tmp_cleanup.log && echo "two items deleted: ok" || { echo "FAIL: the count is not two"; fail=1; }
grep -q 'left alone (running): shard 154' $D/room_tmp_cleanup.log || { echo "FAIL: the real running shard 154 was not recognised"; fail=1; }
echo "-- start, status, stop:"
ROOM_TMP_CLEANUP_EVERY=2 timeout 30 bash $S start 100000; sleep 3; timeout 30 bash $S status | head -n 1; timeout 30 bash $S stop; sleep 1; timeout 30 bash $S status | head -n 1
grep -q 'loop start' $D/room_tmp_cleanup.log && grep -q 'loop stopped by the stop command' $D/room_tmp_cleanup.log && echo "loop start and stop logged: ok" || { echo "FAIL: loop lines"; fail=1; }
[ -e $D/room_tmp_cleanup.pid ] && { echo "FAIL: pid file left"; fail=1; }
echo "-- a second pass with nothing left to do (forced):"; timeout 120 bash $S once force | tail -n 1
kill $U $C $X $P 2>/dev/null; wait $U $C $X $P 2>/dev/null
rm -rf "$R" "$S"
[ $fail -eq 0 ] && echo "ROOM-CLEANUP-TEST-OK" || echo "ROOM-CLEANUP-TEST-FAILED"
} < /dev/null
