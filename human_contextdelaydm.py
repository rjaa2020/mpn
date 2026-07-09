"""Human-facing runner for the contextdelaydm task.

This script generates a single contextdelaydm trial, presents the two stimulus
events to a human participant, and records a click response at the end.
"""

from __future__ import annotations

import argparse
import math
import secrets
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, ttk

import numpy as np

from mpn_tasks import generate_trials


@dataclass
class TrialSpec:
    rule: str
    attend_mod: str
    stim1_idx: int
    stim2_idx: int
    stim1_angle: float
    stim2_angle: float
    stim1_mod1: float
    stim2_mod1: float
    stim1_mod2: float
    stim2_mod2: float
    attended_stim_idx: int
    correct_idx: int


def build_hp(seed: int, rule: str, easy_task: bool = False) -> dict:
    n_eachring = 32
    rules = [rule]
    n_rule = len(rules)
    n_fixate = 1
    num_ring = 2
    n_input = n_fixate + num_ring * n_eachring + n_rule
    n_output = 1 + n_eachring

    return {
        "dt": 20,
        "rng": np.random.RandomState(seed),
        "n_eachring": n_eachring,
        "rules": rules,
        "rule_start": n_input - n_rule,
        "n_input": n_input,
        "n_output": n_output,
        "loss_type": "xe",
        "sigma_x": 0.01,
        "in_out_mode": "high_dim",
        "fixate_off": False,
        "task_info": True,
        "get_meta": True,
        "tau": 200,
        "alpha": 1 - 20 / 200,
        "easy_task": easy_task,
    }


def build_trial_spec(rule: str, seed: int, easy_task: bool) -> tuple[TrialSpec, object]:
    hp = build_hp(seed, rule, easy_task=easy_task)
    trial = generate_trials(
        rule,
        hp,
        mode="random",
        noise_on=False,
        separate_input=False,
        label_strength=False,
        long_delay="normal",
        long_response="normal",
        long_stimulus="normal",
        long_fixation="normal",
        long_all=False,
        batch_size=1,
    )

    meta = trial.meta or {}
    pref = trial.pref
    stim1_idx = int(np.asarray(meta["stim1"]).reshape(-1)[0])
    stim2_idx = int(np.asarray(meta["stim2"]).reshape(-1)[0])
    stim1_angle = float(pref[stim1_idx])
    stim2_angle = float(pref[stim2_idx])

    stim1_mod1 = float(np.asarray(meta["stim1_mod1_strs"]).reshape(-1)[0])
    stim2_mod1 = float(np.asarray(meta["stim2_mod1_strs"]).reshape(-1)[0])
    stim1_mod2 = float(np.asarray(meta["stim1_mod2_strs"]).reshape(-1)[0])
    stim2_mod2 = float(np.asarray(meta["stim2_mod2_strs"]).reshape(-1)[0])
    correct_idx = int(np.asarray(meta["resp1"]).reshape(-1)[0])
    attended_stim_idx = 1 if correct_idx == stim1_idx else 2

    if rule == "contextdelaydm1":
        attend_mod = "modality 1"
    elif rule == "contextdelaydm2":
        attend_mod = "modality 2"
    else:
        attend_mod = "both modalities"

    spec = TrialSpec(
        rule=rule,
        attend_mod=attend_mod,
        stim1_idx=stim1_idx,
        stim2_idx=stim2_idx,
        stim1_angle=stim1_angle,
        stim2_angle=stim2_angle,
        stim1_mod1=stim1_mod1,
        stim2_mod1=stim2_mod1,
        stim1_mod2=stim1_mod2,
        stim2_mod2=stim2_mod2,
        attended_stim_idx=attended_stim_idx,
        correct_idx=correct_idx,
    )
    return spec, trial


class HumanContextDelayDM:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Human ContextDelayDM Runner")
        self.root.geometry("1280x840")

        self.spec: TrialSpec | None = None
        self.trial = None
        self.running = False
        self.response_recorded = False
        self.score = 0
        self.trial_count = 0
        self.after_id = None
        self.current_step = 0
        self.response_choice = None
        self.current_seed = None
        self.auto_advance_delay_ms = 900

        self._setup_style()
        self._build_ui()

    def _setup_style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

    def _build_ui(self):
        self.root.columnconfigure(0, weight=0)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        controls = ttk.Frame(self.root, padding=16)
        controls.grid(row=0, column=0, sticky="ns")

        display = ttk.Frame(self.root, padding=16)
        display.grid(row=0, column=1, sticky="nsew")
        display.columnconfigure(0, weight=1)
        display.rowconfigure(1, weight=1)

        title = ttk.Label(controls, text="ContextDelayDM Human Runner", font=("Helvetica", 15, "bold"))
        title.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))

        ttk.Label(controls, text="Rule").grid(row=1, column=0, sticky="w")
        self.rule_var = tk.StringVar(value="contextdelaydm1")
        ttk.Combobox(
            controls,
            textvariable=self.rule_var,
            values=["contextdelaydm1", "contextdelaydm2", "multidelaydm"],
            state="readonly",
            width=24,
        ).grid(row=1, column=1, sticky="ew", pady=4)

        ttk.Label(controls, text="Seed").grid(row=2, column=0, sticky="w")
        self.seed_var = tk.StringVar(value="1003")
        ttk.Entry(controls, textvariable=self.seed_var, width=26).grid(row=2, column=1, sticky="ew", pady=4)

        ttk.Label(controls, text="Easy task").grid(row=3, column=0, sticky="w")
        self.easy_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, variable=self.easy_var).grid(row=3, column=1, sticky="w", pady=4)

        ttk.Label(controls, text="Randomize each trial").grid(row=4, column=0, sticky="w")
        self.randomize_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(controls, variable=self.randomize_var).grid(row=4, column=1, sticky="w", pady=4)

        ttk.Separator(controls).grid(row=5, column=0, columnspan=2, sticky="ew", pady=10)

        ttk.Label(controls, text="Fixation (ms)").grid(row=6, column=0, sticky="w")
        self.fix_ms_var = tk.StringVar(value="500")
        ttk.Entry(controls, textvariable=self.fix_ms_var, width=26).grid(row=6, column=1, sticky="ew", pady=4)

        ttk.Label(controls, text="Stimulus 1 (ms)").grid(row=7, column=0, sticky="w")
        self.stim1_ms_var = tk.StringVar(value="900")
        ttk.Entry(controls, textvariable=self.stim1_ms_var, width=26).grid(row=7, column=1, sticky="ew", pady=4)

        ttk.Label(controls, text="Delay (ms)").grid(row=8, column=0, sticky="w")
        self.delay_ms_var = tk.StringVar(value="700")
        ttk.Entry(controls, textvariable=self.delay_ms_var, width=26).grid(row=8, column=1, sticky="ew", pady=4)

        ttk.Label(controls, text="Stimulus 2 (ms)").grid(row=9, column=0, sticky="w")
        self.stim2_ms_var = tk.StringVar(value="900")
        ttk.Entry(controls, textvariable=self.stim2_ms_var, width=26).grid(row=9, column=1, sticky="ew", pady=4)

        ttk.Label(controls, text="Response window (ms)").grid(row=10, column=0, sticky="w")
        self.response_ms_var = tk.StringVar(value="4000")
        ttk.Entry(controls, textvariable=self.response_ms_var, width=26).grid(row=10, column=1, sticky="ew", pady=4)

        ttk.Separator(controls).grid(row=11, column=0, columnspan=2, sticky="ew", pady=10)

        ttk.Button(controls, text="Load Trial", command=self.load_trial).grid(row=12, column=0, columnspan=2, sticky="ew", pady=4)
        ttk.Button(controls, text="Start / Restart", command=self.start_trial).grid(row=13, column=0, columnspan=2, sticky="ew", pady=4)
        ttk.Button(controls, text="Reset Score", command=self.reset_score).grid(row=14, column=0, columnspan=2, sticky="ew", pady=4)

        self.score_var = tk.StringVar(value="Score: 0 / 0")
        ttk.Label(controls, textvariable=self.score_var, font=("Helvetica", 11, "bold")).grid(
            row=15, column=0, columnspan=2, sticky="w", pady=(12, 4)
        )

        self.phase_var = tk.StringVar(value="Load a trial to begin.")
        ttk.Label(controls, textvariable=self.phase_var, wraplength=280, justify="left").grid(
            row=16, column=0, columnspan=2, sticky="w", pady=4
        )

        self.canvas = tk.Canvas(display, width=860, height=760, bg="#0f172a", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        self.log_text = tk.Text(display, height=7, wrap="word")
        self.log_text.grid(row=1, column=0, sticky="ew", pady=(12, 0))

        self._draw_idle_screen()

    def _log(self, text: str):
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")

    def _draw_idle_screen(self):
        self.canvas.delete("all")
        self._draw_background()
        self._draw_fixation()
        self._draw_center_text("Load a trial, then click Start")

    def _draw_background(self):
        w = int(self.canvas["width"])
        h = int(self.canvas["height"])
        self.canvas.create_rectangle(0, 0, w, h, fill="#0f172a", outline="")
        self.canvas.create_oval(120, 80, 740, 700, outline="#1f2937", width=2)
        self.canvas.create_oval(190, 150, 670, 630, outline="#1d4ed8", width=1)
        self.canvas.create_oval(250, 210, 610, 570, outline="#dc2626", width=1)

    def _draw_fixation(self):
        cx, cy = 430, 380
        self.canvas.create_line(cx - 12, cy, cx + 12, cy, fill="#e5e7eb", width=3)
        self.canvas.create_line(cx, cy - 12, cx, cy + 12, fill="#e5e7eb", width=3)

    def _draw_center_text(self, text: str):
        self.canvas.create_text(
            430,
            720,
            text=text,
            fill="#e5e7eb",
            font=("Helvetica", 14, "bold"),
        )

    def _polar_to_xy(self, angle: float, radius: float) -> tuple[float, float]:
        cx, cy = 430.0, 380.0
        rot = angle - math.pi / 2.0
        return cx + radius * math.cos(rot), cy + radius * math.sin(rot)

    def _strength_to_radius(self, strength: float) -> float:
        return float(np.clip(10 + (strength - 0.7) * 16, 8, 30))

    def _selection_radius(self) -> float:
        return 24.0

    def load_trial(self):
        try:
            rule = self.rule_var.get()
            base_seed = int(self.seed_var.get())
            seed = secrets.randbelow(2_000_000_000) if self.randomize_var.get() else base_seed
            easy_task = bool(self.easy_var.get())
            self.spec, self.trial = build_trial_spec(rule, seed, easy_task)
            self.current_seed = seed
            self.phase_var.set(
                f"Loaded {rule}. Seed {seed}. Attend {self.spec.attend_mod}. Correct response is choice {self.spec.attended_stim_idx}."
            )
            self._draw_trial_preview("Loaded trial")
            self._log(
                f"Loaded trial: rule={rule}, attend={self.spec.attend_mod}, "
                f"seed={seed}, stim1_idx={self.spec.stim1_idx}, stim2_idx={self.spec.stim2_idx}, "
                f"correct_choice={self.spec.attended_stim_idx}"
            )
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))

    def _draw_trial_preview(self, label: str):
        if self.spec is None:
            self._draw_idle_screen()
            return

        self.canvas.delete("all")
        self._draw_background()
        self._draw_fixation()
        self._draw_center_text(label)

    def _parse_ms(self, variable: tk.StringVar, name: str) -> int:
        value = int(variable.get())
        if value <= 0:
            raise ValueError(f"{name} must be positive")
        return value

    def _phase_schedule(self) -> list[tuple[str, int]]:
        return [
            ("fixation", self._parse_ms(self.fix_ms_var, "Fixation")),
            ("stim1", self._parse_ms(self.stim1_ms_var, "Stimulus 1")),
            ("delay1", self._parse_ms(self.delay_ms_var, "Delay")),
            ("stim2", self._parse_ms(self.stim2_ms_var, "Stimulus 2")),
            ("delay2", self._parse_ms(self.delay_ms_var, "Delay")),
            ("response", self._parse_ms(self.response_ms_var, "Response window")),
        ]

    def start_trial(self, reload_trial: bool | None = None):
        if reload_trial is None:
            reload_trial = self.randomize_var.get() or self.spec is None

        if reload_trial:
            self.load_trial()
            if self.spec is None:
                return

        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

        self.running = True
        self.response_recorded = False
        self.response_choice = None
        self.current_step = 0
        self.trial_count += 1

        self.phase_schedule = self._phase_schedule()
        self.phase_steps = []
        total = 0
        for phase, ms in self.phase_schedule:
            total += ms
            self.phase_steps.append((phase, total))

        self.phase_var.set(
            f"Trial {self.trial_count}: focus on {self.spec.attend_mod}. Click the stronger location at response."
        )
        self._log(f"Starting trial {self.trial_count}")
        self._step_trial()

    def _current_phase(self) -> str:
        elapsed = self.current_step * 20
        for phase, end in self.phase_steps:
            if elapsed < end:
                return phase
        return "done"

    def _step_trial(self):
        if not self.running or self.spec is None:
            return

        phase = self._current_phase()
        self.render_phase(phase)

        if phase == "done":
            self.running = False
            return

        if phase == "response" and self.response_recorded:
            self.running = False
            return

        self.current_step += 1
        self.after_id = self.root.after(20, self._step_trial)

    def render_phase(self, phase: str):
        self.canvas.delete("all")
        self._draw_background()
        self._draw_fixation()

        if self.spec is None:
            self._draw_center_text("Load a trial")
            return

        if phase == "fixation":
            self.phase_var.set(f"Fixate. Attend {self.spec.attend_mod}.")
            self._draw_center_text("Fixation")
            return

        if phase == "stim1":
            self.phase_var.set(f"Stimulus 1. Attend {self.spec.attend_mod}.")
            self._draw_stimulus(self.spec.stim1_angle, self.spec.stim1_mod1, self.spec.stim1_mod2, label="1")
            self._draw_center_text("Stimulus 1")
            return

        if phase == "delay1":
            self.phase_var.set("Delay 1. Keep the attended location in mind.")
            self._draw_center_text("Delay")
            return

        if phase == "stim2":
            self.phase_var.set(f"Stimulus 2. Attend {self.spec.attend_mod}.")
            self._draw_stimulus(self.spec.stim2_angle, self.spec.stim2_mod1, self.spec.stim2_mod2, label="2")
            self._draw_center_text("Stimulus 2")
            return

        if phase == "delay2":
            self.phase_var.set("Delay 2. Prepare to respond.")
            self._draw_center_text("Delay")
            return

        if phase == "response":
            self.phase_var.set("Response window. Click the stronger location for the attended modality.")
            self._draw_response_options()
            self._draw_center_text("Click choice 1 or 2")
            return

        if phase == "done":
            self._draw_feedback()
            return

    def _draw_stimulus(self, angle: float, mod1_strength: float, mod2_strength: float, label: str):
        x1, y1 = self._polar_to_xy(angle, 220)
        x2, y2 = self._polar_to_xy(angle, 150)

        radius1 = self._strength_to_radius(mod1_strength)
        radius2 = self._strength_to_radius(mod2_strength)

        self.canvas.create_oval(
            x1 - radius1,
            y1 - radius1,
            x1 + radius1,
            y1 + radius1,
            fill="#ef4444",
            outline="#fecaca",
            width=2,
        )
        self.canvas.create_oval(
            x2 - radius2,
            y2 - radius2,
            x2 + radius2,
            y2 + radius2,
            fill="#3b82f6",
            outline="#bfdbfe",
            width=2,
        )
        self.canvas.create_text(x1, y1 - 28, text=label, fill="#fee2e2", font=("Helvetica", 14, "bold"))

    def _attended_mod_values(self) -> tuple[float, float]:
        assert self.spec is not None
        if self.spec.attend_mod == "modality 1":
            return self.spec.stim1_mod1, self.spec.stim2_mod1
        if self.spec.attend_mod == "modality 2":
            return self.spec.stim1_mod2, self.spec.stim2_mod2
        return self.spec.stim1_mod1 + self.spec.stim1_mod2, self.spec.stim2_mod1 + self.spec.stim2_mod2

    def _draw_response_options(self):
        assert self.spec is not None
        r = self._selection_radius()
        x1, y1 = self._polar_to_xy(self.spec.stim1_angle, 220)
        x2, y2 = self._polar_to_xy(self.spec.stim2_angle, 220)

        self.canvas.create_oval(x1 - r, y1 - r, x1 + r, y1 + r, outline="#facc15", width=4)
        self.canvas.create_oval(x2 - r, y2 - r, x2 + r, y2 + r, outline="#facc15", width=4)
        self.canvas.create_text(x1, y1 - 30, text="1", fill="#fef08a", font=("Helvetica", 16, "bold"))
        self.canvas.create_text(x2, y2 - 30, text="2", fill="#fef08a", font=("Helvetica", 16, "bold"))

    def _draw_feedback(self):
        assert self.spec is not None
        self.canvas.delete("all")
        self._draw_background()
        self._draw_fixation()

        x1, y1 = self._polar_to_xy(self.spec.stim1_angle, 220)
        x2, y2 = self._polar_to_xy(self.spec.stim2_angle, 220)
        r = self._selection_radius()
        correct_choice = self.spec.attended_stim_idx

        if correct_choice == 1:
            self.canvas.create_oval(x1 - r, y1 - r, x1 + r, y1 + r, outline="#22c55e", width=5)
            self.canvas.create_oval(x2 - r, y2 - r, x2 + r, y2 + r, outline="#ef4444", width=3)
        else:
            self.canvas.create_oval(x2 - r, y2 - r, x2 + r, y2 + r, outline="#22c55e", width=5)
            self.canvas.create_oval(x1 - r, y1 - r, x1 + r, y1 + r, outline="#ef4444", width=3)

        if self.response_choice is None:
            msg = f"Time out. Correct choice was {correct_choice}."
        else:
            msg = (
                f"You chose {'1' if self.response_choice == self.spec.stim1_idx else '2'}. "
                f"Correct choice was {correct_choice}."
            )
        self._draw_center_text(msg)
        self.phase_var.set(msg)
        self.root.after(self.auto_advance_delay_ms, self.next_trial)

    def on_canvas_click(self, event):
        if self.spec is None or self.running is False:
            return
        phase = self._current_phase()
        if phase != "response" or self.response_recorded:
            return

        x1, y1 = self._polar_to_xy(self.spec.stim1_angle, 220)
        x2, y2 = self._polar_to_xy(self.spec.stim2_angle, 220)
        d1 = (event.x - x1) ** 2 + (event.y - y1) ** 2
        d2 = (event.x - x2) ** 2 + (event.y - y2) ** 2
        chosen_idx = self.spec.stim1_idx if d1 <= d2 else self.spec.stim2_idx
        self.response_choice = chosen_idx
        self.response_recorded = True

        correct = (chosen_idx == self.spec.stim1_idx and self.spec.attended_stim_idx == 1) or (
            chosen_idx == self.spec.stim2_idx and self.spec.attended_stim_idx == 2
        )
        if correct:
            self.score += 1

        self.score_var.set(f"Score: {self.score} / {self.trial_count}")
        self._log(
            f"Response: chose {'1' if chosen_idx == self.spec.stim1_idx else '2'}; "
            f"correct={'yes' if correct else 'no'}"
        )

        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

        self.running = False
        self.render_phase("done")

    def reset_score(self):
        self.score = 0
        self.trial_count = 0
        self.score_var.set("Score: 0 / 0")
        self.phase_var.set("Score reset.")
        self._log("Score reset.")

    def next_trial(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

        self.running = False
        self.response_recorded = False
        self.response_choice = None

        self.start_trial(reload_trial=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rule",
        default="contextdelaydm1",
        choices=["contextdelaydm1", "contextdelaydm2", "multidelaydm"],
    )
    parser.add_argument("--seed", type=int, default=1003)
    parser.add_argument("--easy-task", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    root = tk.Tk()
    app = HumanContextDelayDM(root)
    app.rule_var.set(args.rule)
    app.seed_var.set(str(args.seed))
    app.easy_var.set(args.easy_task)
    root.mainloop()


if __name__ == "__main__":
    main()