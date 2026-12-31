"""R26 training hooks. Nothing here runs unless train.py gets --r26-arm or --r26-hooks-dir.

  strict rule    the strict limb rule (ankles and wrists, 3D) is evaluated where the termination manager reads its
                 inputs, for every environment and step. With --r26-arm B it no longer ends an episode: the term is
                 removed from the configuration and only logged here; the root position, root tilt, joint speed and
                 time-out terms stay.
  start bins     with MOTION_START_SAMPLING=return the training loop feeds SuperMimic's ReturnSampler (return_sampling.py,
                 copied from the SuperMimic workspace) with the six tracking rewards of the real rollouts and puts its
                 distribution on the motion command: explore 0.5 / focus 0.4 / keep 0.1 (return_sampling.py defaults).
  ledger         one line per episode: start frame, end frame, length, how it ended, reward sums, the strict rule's
                 first crossing, how long it lasted and whether the limb came back; a summary every 100 iterations.
  transitions    with --r26-record-steps N: per step and environment, the policy observation after the step, the
                 action, rewards, flags, the physical state after the physics step and before any reset, the reference
                 index before and after; one npz shard per 100 iterations with a sha256 sidecar (for arm C's model).
"""
import hashlib
import json
import os
import time

import numpy as np
import torch

TRACKING = ("motion_global_anchor_pos", "motion_global_anchor_ori", "motion_body_pos", "motion_body_ori",
            "motion_body_lin_vel", "motion_body_ang_vel")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
PHASES = (164, 247)            # first 50 Hz reference indices of TURN and SIT in labsofa_ep10000 (input frames 98, 148)
SHARD_ITERS = 100
SKIP_OBS = ("critic_temporal",)    # 5,160 floats per env-step (R26 smoke): not recorded, see _buffer


def _robot_state(env, bodies):
    """Physical state after this step's physics (called before any reset)."""
    r = env.scene.articulations["robot"]
    out = {"root_pos": r.data.root_pos_w, "root_quat": r.data.root_quat_w, "root_lin_vel": r.data.root_lin_vel_w,
           "root_ang_vel": r.data.root_ang_vel_w, "joint_pos": r.data.joint_pos, "joint_vel": r.data.joint_vel}
    try:
        cf = env.scene.sensors["contact_forces"]
        names = [str(n) for n in cf.body_names]
        out["force"] = cf.data.net_forces_w[:, [names.index(b) for b in bodies]]
    except Exception:
        pass
    return {k: v.detach().clone() for k, v in out.items()}


# State of the strict-rule capture. Module level on purpose: train.py pickles the environment configuration, so the
# function put on the termination term must be an importable module function, not a closure.
_CAP = {"active": False, "bodies": None, "threshold": None, "orig": None, "strict": None, "err": None, "state": None, "calls": 0}


def anchor_pos_with_capture(env, command_name, threshold):
    """The anchor-position termination as configured, plus the strict limb rule and the physical state read at the
    same call (after the step's physics, before any reset); the R26 hooks pick them up after the step."""
    out = _CAP["orig"](env, command_name, threshold)
    try:
        from halo_tracker.tasks.manager_based.tracking.g1.mdp import bad_motion_body_pos

        c = env.command_manager.get_term(command_name)
        bi = [list(c.cfg.body_names).index(b) for b in _CAP["bodies"]]
        err = torch.norm(c.body_pos_relative_w[:, bi] - c.robot_body_pos_w[:, bi], dim=-1)
        _CAP["err"] = err.max(dim=-1).values
        _CAP["strict"] = bad_motion_body_pos(env, command_name, _CAP["threshold"], _CAP["bodies"])   # one flag per env
        _CAP["state"] = _robot_state(env, _CAP["bodies"])
    except Exception as e:                       # never break training over the logging
        _CAP["error"] = repr(e)[:200]
    _CAP["calls"] += 1
    return out


def motion_report(env, path):
    """R27: what the motion command actually loaded, written before training starts. Number of clips, the per-env
    compatible clip counts and their union, the motion store, clip lengths, and the clips and start frames the
    environments were given at their first reset."""
    import numpy as np

    c = env.command_manager.get_term("motion")
    m = c.motion
    sizes = [int(b.numel()) for b in c._env_compatible_motions]
    union = torch.unique(torch.cat([b.to(c.device) for b in c._env_compatible_motions])).numel() if c._env_compatible_motions else 0
    bounds = np.array(m.motion_boundaries)
    lengths = np.diff(bounds, axis=1).reshape(-1)
    ids = m.get_motion_id(c.time_steps).detach().cpu().numpy()
    rel = (c.time_steps.detach().cpu().numpy() - m.motion_start_indices.detach().cpu().numpy()[ids])
    frac = rel / np.maximum(lengths[ids], 1)
    rep = {
        "num_motions": int(m.num_motions), "num_envs": int(env.num_envs), "total_frames": int(m.time_step_total),
        "motion_store": "cpu" if type(getattr(m, "joint_pos")).__name__ == "HostStore" else "accelerator",
        "clip_frames": {"min": int(lengths.min()), "median": float(np.median(lengths)), "max": int(lengths.max())},
        "compatible_per_env": {"min": min(sizes), "max": max(sizes)} if sizes else None,
        "compatible_union": int(union), "motion_files_first_last": [str(f) for f in (m.motion_files[:2] + m.motion_files[-1:])] if hasattr(m, "motion_files") else None,
        "first_reset": {"distinct_clips": int(len(np.unique(ids))), "clips": ids.tolist(),
                        "start_fraction_of_clip": {"min": float(frac.min()), "median": float(np.median(frac)), "max": float(frac.max())},
                        "start_at_frame_0": int((rel == 0).sum())},
        "fps": float(np.asarray(m.fps).reshape(-1)[0]),
    }
    json.dump(rep, open(path, "w"), indent=1)
    print(f"[r27] motion report: {rep['num_motions']} clips, {rep['total_frames']} frames, store {rep['motion_store']}, "
          f"compatible per env {rep['compatible_per_env']} union {rep['compatible_union']}, first reset covers "
          f"{rep['first_reset']['distinct_clips']} clips", flush=True)
    return rep


def install_strict_capture(env_cfg):
    """Put the capture on the anchor-position termination; returns the module-level state dict."""
    term = env_cfg.terminations.ee_body_pos
    _CAP.update({"bodies": list(term.params["body_names"]), "threshold": float(term.params["threshold"]),
                 "orig": env_cfg.terminations.anchor_pos.func, "active": True})
    env_cfg.terminations.anchor_pos.func = anchor_pos_with_capture
    return _CAP


class HookedEnv:
    """What the RL runner sees: the wrapped environment, with step() going through the hooks."""

    def __init__(self, env, hooks):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_hooks", hooks)

    def step(self, actions):
        return self._hooks.step(actions, self._env.step)

    def __getattr__(self, name):
        return getattr(self._env, name)


class R26Hooks:
    def __init__(self, venv, cap, out_dir, args, agent_cfg):
        self.venv, self.env, self.cap = venv, venv.unwrapped, cap
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.cmd = self.env.command_manager.get_term("motion")
        self.rm, self.tm = self.env.reward_manager, self.env.termination_manager
        self.term_names = [str(n) for n in self.rm._term_names]
        self.tracking_idx = [self.term_names.index(n) for n in TRACKING if n in self.term_names]
        assert len(self.tracking_idx) == 6, self.term_names
        dev = self.env.device
        self.n = int(self.env.num_envs)
        self.spi = int(agent_cfg.num_steps_per_env)
        z = lambda: torch.zeros(self.n, dtype=torch.long, device=dev)     # noqa: E731
        self.t = 0
        self.ep_step, self.run, self.longest, self.clean_after, self.start, self.ep_count = z(), z(), z(), z(), z(), z()
        self.viol_steps = z()
        self.first_viol = torch.full((self.n,), -1, dtype=torch.long, device=dev)
        self.recovered = torch.zeros(self.n, dtype=torch.bool, device=dev)
        self.max_err = torch.zeros(self.n, device=dev)
        self.track_sum = torch.zeros(self.n, device=dev)
        self.rew_sum = torch.zeros(self.n, device=dev)
        self.term_sum = torch.zeros(self.n, len(self.term_names), device=dev)   # per-term episode sums, as the reward manager keeps them
        self.dt = float(self.env.step_dt)
        self.new_ep = torch.ones(self.n, dtype=torch.bool, device=dev)
        self.recover_steps = int(getattr(args, "r26_recover_steps", 5))
        self.record_until = int(getattr(args, "r26_record_steps", 0) or 0) * self.spi
        self.lines, self.buf, self.shards, self.summaries = [], [], [], []
        self.obs_meta = None
        self.row_shapes = None
        self.sampler, self.sampler_updates = None, 0
        if os.environ.get("MOTION_START_SAMPLING", "") == "return":
            from return_sampling import ReturnSampler, ReturnSamplerCfg
            max_r = sum(abs(float(self.rm._term_cfgs[i].weight)) for i in self.tracking_idx)   # each kernel is at most 1
            self.sampler = ReturnSampler(ReturnSamplerCfg(horizon=self.spi), self.cmd.bin_count,
                                         self.cmd.motion.time_step_total, self.n, max_r, device=str(dev))
        r = self.env.scene.articulations["robot"]
        meta = {"bodies": self.cap["bodies"], "threshold": self.cap["threshold"], "num_envs": self.n,
                "steps_per_iteration": self.spi, "bin_count": int(self.cmd.bin_count),
                "frame_count": int(self.cmd.motion.time_step_total), "phases_first_index": list(PHASES),
                "reward_terms": self.term_names, "tracking_terms": list(TRACKING),
                "tracking_weights": [float(self.rm._term_cfgs[i].weight) for i in self.tracking_idx],
                "joint_names": [str(n) for n in r.data.joint_names], "body_names": [str(n) for n in r.data.body_names],
                "env_origins": self.env.scene.env_origins.detach().cpu().round(decimals=5).tolist(),
                "recover_steps": self.recover_steps, "start_sampling": self.sampler is not None,
                "start_frames_min": int(min(self.cmd.motion.motion_start_indices.tolist())),
                "record_until_step": self.record_until, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if self.sampler is not None:
            meta["sampler"] = {k: getattr(self.sampler.cfg, k) for k in ("gamma", "horizon", "memory", "steepness", "explore", "keep")}
            meta["sampler"]["v_max"] = float(self.sampler.v_max)
        json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
        self.meta = meta

    def proxy(self):
        return HookedEnv(self.venv, self)

    # -- one environment step ---------------------------------------------------------------------------
    def step(self, actions, step):
        cmd = self.cmd
        frames = cmd.time_steps.clone()
        self.start = torch.where(self.new_ep, frames, self.start)
        self.new_ep[:] = False
        obs, rew, dones, extras = step(actions)
        cap = self.cap
        if cap["strict"] is None:
            raise RuntimeError("the strict rule was not captured: " + str(cap.get("error")))
        term = self.env.reset_terminated.clone()
        tout = self.env.reset_time_outs.clone()
        clip = self.tm.get_term("motion_ends").clone() if "motion_ends" in self.tm.active_terms else torch.zeros_like(term)
        track = self.rm._step_reward[:, self.tracking_idx].sum(1)      # kernel x weight per tracking term, this step
        self.t += 1
        s = cap["strict"].bool()
        newly = s & (self.first_viol < 0)
        self.first_viol = torch.where(newly, self.ep_step, self.first_viol)
        self.viol_steps += s.long()
        self.run = torch.where(s, self.run + 1, torch.zeros_like(self.run))
        self.longest = torch.maximum(self.longest, self.run)
        had = self.first_viol >= 0
        self.clean_after = torch.where(had & ~s, self.clean_after + 1, torch.where(had & s, torch.zeros_like(self.clean_after), self.clean_after))
        self.recovered |= self.clean_after >= self.recover_steps
        self.max_err = torch.maximum(self.max_err, cap["err"])
        d = dones.bool()
        if self.t <= self.record_until:
            self._buffer(actions, obs, rew, track, term, tout, clip, d, s, cap, frames)
        if bool(d.any()):
            self._episodes(d, frames, term, tout, clip, track, rew)
        self.track_sum += track
        self.rew_sum += rew
        self.term_sum += self.rm._step_reward * self.dt
        self.ep_step += 1
        if self.sampler is not None:
            dist = self.sampler.record(frames, track, term, clip, tout & ~clip)
            if dist is not None:
                self.sampler_updates += 1
                cmd.set_start_distribution(dist)
                if self.sampler_updates % 25 == 1:
                    self._sampler_state()
        if self.t % (SHARD_ITERS * self.spi) == 0:
            try:
                self._flush()
            except Exception as e:
                print(f"[r26] flush failed at step {self.t}: {e!r}", flush=True)
        return obs, rew, dones, extras

    # -- episode ledger ---------------------------------------------------------------------------------
    def _episodes(self, d, frames, term, tout, clip, track, rew):
        # The managers' episode information in extras["log"] is a mean over the reset environments in this Isaac Lab
        # version, so the per-environment sums are kept here and the terms that fired are read from the manager.
        sums_all = (self.term_sum + self.rm._step_reward * self.dt).detach().cpu().tolist()
        for i in d.nonzero().squeeze(-1).tolist():
            sums = {name: round(sums_all[i][j], 4) for j, name in enumerate(self.term_names)}
            fired = [name for name in self.tm.active_terms if bool(self.tm.get_term(name)[i])]
            end = int(frames[i])
            self.lines.append({
                "t": self.t, "env": i, "ep": int(self.ep_count[i]), "start": int(self.start[i]), "end": end,
                "len": int(self.ep_step[i]) + 1, "terminated": bool(term[i]), "time_out": bool(tout[i] and not clip[i]),
                "clip_end": bool(clip[i]), "terms": fired, "reward_sum": round(float(self.rew_sum[i] + rew[i]), 4),
                "tracking_sum": round(float(self.track_sum[i] + track[i]), 4), "reward_terms": sums,
                "first_viol_step": None if self.first_viol[i] < 0 else int(self.first_viol[i]),
                "viol_steps": int(self.viol_steps[i]), "longest_viol_run": int(self.longest[i]),
                "recovered": bool(self.recovered[i]), "max_ee_err": round(float(self.max_err[i]), 4),
                "phase_reached": "WALK" if end < PHASES[0] else "TURN" if end < PHASES[1] else "SIT"})
        ids = d.nonzero().squeeze(-1)
        for buf in (self.ep_step, self.viol_steps, self.run, self.longest, self.clean_after):
            buf[ids] = 0
        self.first_viol[ids] = -1
        self.recovered[ids] = False
        self.max_err[ids] = 0.0
        self.track_sum[ids] = 0.0
        self.rew_sum[ids] = 0.0
        self.term_sum[ids] = 0.0
        self.ep_count[ids] += 1
        self.new_ep[ids] = True

    # -- transition shards -------------------------------------------------------------------------------
    def _buffer(self, actions, obs, rew, track, term, tout, clip, d, s, cap, frames):
        st = cap["state"]
        row = {"act": actions.detach().cpu().numpy().astype(np.float32),
               "rew": rew.detach().cpu().numpy().astype(np.float32), "track": track.detach().cpu().numpy().astype(np.float32),
               "done": d.long().cpu().numpy().astype(np.int8), "terminated": term.long().cpu().numpy().astype(np.int8),
               "time_out": tout.long().cpu().numpy().astype(np.int8), "clip_end": clip.long().cpu().numpy().astype(np.int8),
               "strict": s.long().cpu().numpy().astype(np.int8),
               "ee_err": cap["err"].detach().cpu().numpy().astype(np.float32),
               "frame": frames.cpu().numpy().astype(np.int32),
               "frame_after": self.cmd.time_steps.detach().cpu().numpy().astype(np.int32)}
        # every observation group the actor and critic see (the PreRL task exposes critic_state, critic_temporal,
        # critic_height), flattened per environment; their shapes go into meta.json once
        first = self.obs_meta is None
        if first:
            self.obs_meta = {"skipped": list(SKIP_OBS)}
        for k in obs.keys():
            if str(k) in SKIP_OBS:                        # the temporal group is a history of the state group: rebuilt offline
                continue
            v = obs[k]
            row["obs_" + str(k)] = v.detach().reshape(v.shape[0], -1).cpu().numpy().astype(np.float32)
            self.obs_meta[str(k)] = {"shape": [int(x) for x in v.shape[1:]], "flattened": int(v[0].numel())}
        if first:
            self.meta["obs"] = self.obs_meta
            json.dump(self.meta, open(os.path.join(self.out, "meta.json"), "w"), indent=1)
        for k, v in st.items():
            row[k] = np.atleast_1d(v.cpu().numpy().astype(np.float32))
        if self.row_shapes is None:                       # once: what a row holds
            self.row_shapes = {k: list(v.shape) for k, v in row.items()}
            self.meta["row_shapes"] = self.row_shapes
            json.dump(self.meta, open(os.path.join(self.out, "meta.json"), "w"), indent=1)
            print(f"[r26] transition row shapes: {self.row_shapes}", flush=True)
        self.buf.append(row)

    def _flush(self):
        it1 = self.t // self.spi
        it0 = it1 - SHARD_ITERS
        if self.lines:
            p = os.path.join(self.out, f"episodes_{it0:05d}_{it1:05d}.jsonl")
            self._write_episodes(p, it0, it1)
        if self.buf:
            self._shard(self.t - len(self.buf) + 1, self.t)

    def _flush_partial(self):
        it1 = max(self.t // self.spi, 0)
        it0 = max(it1 - SHARD_ITERS, 0)
        if self.lines:
            self._write_episodes(os.path.join(self.out, f"episodes_{it1:05d}_partial.jsonl"), it0, it1)
        if self.buf:
            self._shard(self.t - len(self.buf) + 1, self.t)

    def _write_episodes(self, p, it0, it1):
        with open(p, "w") as f:
            for line in self.lines:
                f.write(json.dumps(line) + "\n")
        self._summary(it0, it1, p)
        self.lines = []

    def _summary(self, it0, it1, path):
        ls = self.lines
        n = len(ls)
        by_phase = {p: sum(1 for x in ls if x["phase_reached"] == p) for p in ("WALK", "TURN", "SIT")}
        viol = [x for x in ls if x["first_viol_step"] is not None]
        ends = {}
        for x in ls:
            for key in (["clip_end"] if x["clip_end"] else []) + (["time_out"] if x["time_out"] else []) + x["terms"]:
                ends[key] = ends.get(key, 0) + 1
        hist = [0] * self.meta["bin_count"]
        for x in ls:
            hist[min(x["start"] * self.meta["bin_count"] // self.meta["frame_count"], self.meta["bin_count"] - 1)] += 1
        step_reward = [x["tracking_sum"] / x["len"] for x in ls]
        s = {"iters": [it0, it1], "episodes": n, "file": os.path.basename(path), "mean_len": round(sum(x["len"] for x in ls) / n, 2),
             "phase_reached": by_phase, "end_counts": ends,
             "episodes_with_strict_violation": len(viol),
             "first_viol_step_mean": (round(sum(x["first_viol_step"] for x in viol) / len(viol), 2) if viol else None),
             "recovered": sum(1 for x in viol if x["recovered"]),
             "longest_viol_run_mean": (round(sum(x["longest_viol_run"] for x in viol) / len(viol), 2) if viol else None),
             "mean_tracking_reward_per_step": round(sum(step_reward) / n, 4),
             "start_hist_bins": hist,
             "episodes_starting_at_0": sum(1 for x in ls if x["start"] == 0),
             "strict_calls": self.cap["calls"], "capture_error": self.cap.get("error")}
        self.summaries.append(s)
        json.dump(self.summaries, open(os.path.join(self.out, "episode_summary.json"), "w"), indent=1)
        print(f"[r26] iterations {it0}-{it1}: {n} episodes, mean length {s['mean_len']}, reached {by_phase}, "
              f"strict violations in {len(viol)} (recovered {s['recovered']}), tracking reward/step {s['mean_tracking_reward_per_step']}",
              flush=True)

    def _shard(self, step_start, step_end):
        """Every buffered step, in order: [env, time] arrays; the step index of every row is in 'step'."""
        name = f"transitions_s{step_start:06d}_{step_end:06d}.npz"
        p = os.path.join(self.out, name)
        try:
            arrs = {k: np.concatenate([np.atleast_1d(r[k]) for r in self.buf], axis=0) for k in self.buf[0]}
        except Exception as e:                           # recording must never end the training
            bad = {k: sorted({str(np.shape(r[k])) for r in self.buf}) for k in self.buf[0]
                   if len({np.shape(r[k]) for r in self.buf}) > 1}
            self.record_error = f"{e!r} shapes {bad}"
            print(f"[r26] transition recording stopped: {self.record_error}", flush=True)
            self.buf = []
            self.record_until = -1
            return
        arrs["step"] = np.repeat(np.arange(step_start, step_end + 1, dtype=np.int32), self.n)
        arrs["env"] = np.tile(np.arange(self.n, dtype=np.int16), step_end - step_start + 1)
        np.savez(p, **arrs)
        self.buf = []
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        self.shards.append({"file": name, "rows": int(arrs["rew"].shape[0]), "steps": [step_start, step_end],
                            "sha256": h.hexdigest(), "bytes": os.path.getsize(p)})
        json.dump(self.shards, open(os.path.join(self.out, "shards.json"), "w"), indent=1)

    # -- the start sampler's state -------------------------------------------------------------------------
    def _sampler_state(self):
        sp = self.sampler
        rec = {"update": self.sampler_updates, "iteration": round(self.t / self.spi, 2),
               "value": [round(float(v), 3) for v in sp.value.tolist()], "count": [int(c) for c in sp.count.tolist()],
               "distribution": [round(float(v), 5) for v in self._last_dist()], "effort": [round(float(v), 4) for v in sp.effort.tolist()]}
        json.dump(rec, open(os.path.join(self.out, "sampler_state.json"), "w"), indent=1)
        with open(os.path.join(self.out, "sampler_history.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _last_dist(self):
        cfg = self.sampler.cfg
        focus = torch.softmax(-cfg.steepness * self.sampler.value / self.sampler.v_max, dim=0)
        keep = (self.sampler.effort / self.sampler.effort.sum()).float()
        return cfg.explore / self.sampler.bin_count + (1.0 - cfg.explore - cfg.keep) * focus + cfg.keep * keep

    def close(self):
        try:
            self._flush_partial()
        except Exception as e:
            self.record_error = repr(e)[:300]
            print(f"[r26] final flush failed: {self.record_error}", flush=True)
        if self.sampler is not None:
            self._sampler_state()
        print(f"[r26] hooks closed: {sum(s['episodes'] for s in self.summaries)} episodes in summaries, {len(self.shards)} shards",
              flush=True)
