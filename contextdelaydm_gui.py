"""
GUI for exploring the contextdelaydm task interactively.
Allows users to set parameters, generate trials, and visualize the results.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import sys

# Import task functions
from mpn_tasks import contextdelaydm1, contextdelaydm2, multidelaydm


class ContextDelayDMGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Context-Delay-DM Task Explorer")
        self.root.geometry("1000x800")
        
        self.trial = None
        self.current_config = {}
        
        self.create_widgets()
    
    def create_widgets(self):
        """Create and layout all GUI elements."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        
        # Left panel: Parameters
        left_panel = ttk.LabelFrame(main_frame, text="Task Parameters", padding="10")
        left_panel.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        # Task rule selection
        ttk.Label(left_panel, text="Task Rule:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.rule_var = tk.StringVar(value="contextdelaydm1")
        rule_combo = ttk.Combobox(
            left_panel, 
            textvariable=self.rule_var,
            values=["contextdelaydm1", "contextdelaydm2", "multidelaydm"],
            state="readonly",
            width=20
        )
        rule_combo.grid(row=0, column=1, sticky=tk.W, pady=5)
        
        # Mode selection
        ttk.Label(left_panel, text="Mode:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.mode_var = tk.StringVar(value="random")
        mode_combo = ttk.Combobox(
            left_panel,
            textvariable=self.mode_var,
            values=["random", "random_batch", "test", "psychometric"],
            state="readonly",
            width=20
        )
        mode_combo.grid(row=1, column=1, sticky=tk.W, pady=5)
        
        # Batch size
        ttk.Label(left_panel, text="Batch Size:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.batch_size_var = tk.StringVar(value="32")
        batch_spinbox = ttk.Spinbox(
            left_panel,
            from_=1,
            to=256,
            textvariable=self.batch_size_var,
            width=20
        )
        batch_spinbox.grid(row=2, column=1, sticky=tk.W, pady=5)
        
        # Seed
        ttk.Label(left_panel, text="Random Seed:").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.seed_var = tk.StringVar(value="1003")
        seed_spinbox = ttk.Spinbox(
            left_panel,
            from_=0,
            to=10000,
            textvariable=self.seed_var,
            width=20
        )
        seed_spinbox.grid(row=3, column=1, sticky=tk.W, pady=5)
        
        # Timing parameters
        ttk.Label(left_panel, text="Timing Parameters:").grid(row=4, column=0, columnspan=2, sticky=tk.W, pady=(10, 5))
        
        ttk.Label(left_panel, text="Long Delay:").grid(row=5, column=0, sticky=tk.W, pady=5)
        self.long_delay_var = tk.StringVar(value="normal")
        long_delay_combo = ttk.Combobox(
            left_panel,
            textvariable=self.long_delay_var,
            values=["normal", "long"],
            state="readonly",
            width=20
        )
        long_delay_combo.grid(row=5, column=1, sticky=tk.W, pady=5)
        
        ttk.Label(left_panel, text="Long Response:").grid(row=6, column=0, sticky=tk.W, pady=5)
        self.long_response_var = tk.StringVar(value="normal")
        long_response_combo = ttk.Combobox(
            left_panel,
            textvariable=self.long_response_var,
            values=["normal", "long"],
            state="readonly",
            width=20
        )
        long_response_combo.grid(row=6, column=1, sticky=tk.W, pady=5)
        
        ttk.Label(left_panel, text="Long Stimulus:").grid(row=7, column=0, sticky=tk.W, pady=5)
        self.long_stimulus_var = tk.StringVar(value="normal")
        long_stimulus_combo = ttk.Combobox(
            left_panel,
            textvariable=self.long_stimulus_var,
            values=["normal", "long"],
            state="readonly",
            width=20
        )
        long_stimulus_combo.grid(row=7, column=1, sticky=tk.W, pady=5)
        
        ttk.Label(left_panel, text="Long Fixation:").grid(row=8, column=0, sticky=tk.W, pady=5)
        self.long_fixation_var = tk.StringVar(value="normal")
        long_fixation_combo = ttk.Combobox(
            left_panel,
            textvariable=self.long_fixation_var,
            values=["normal", "long"],
            state="readonly",
            width=20
        )
        long_fixation_combo.grid(row=8, column=1, sticky=tk.W, pady=5)
        
        ttk.Label(left_panel, text="Long All:").grid(row=9, column=0, sticky=tk.W, pady=5)
        self.long_all_var = tk.BooleanVar(value=False)
        long_all_check = ttk.Checkbutton(left_panel, variable=self.long_all_var)
        long_all_check.grid(row=9, column=1, sticky=tk.W, pady=5)
        
        # Stimulus parameters
        ttk.Label(left_panel, text="Stimulus Parameters:").grid(row=10, column=0, columnspan=2, sticky=tk.W, pady=(10, 5))
        
        ttk.Label(left_panel, text="Stimulus Coherence Range:").grid(row=11, column=0, sticky=tk.W, pady=5)
        self.stim_coh_var = tk.StringVar(value="0.08, 0.16, 0.32")
        stim_coh_entry = ttk.Entry(left_panel, textvariable=self.stim_coh_var, width=20)
        stim_coh_entry.grid(row=11, column=1, sticky=tk.W, pady=5)
        
        ttk.Label(left_panel, text="(comma-separated values)", font=("Arial", 8)).grid(row=12, column=1, sticky=tk.W)
        
        # Buttons
        button_frame = ttk.Frame(left_panel)
        button_frame.grid(row=13, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=20)
        
        ttk.Button(button_frame, text="Generate Trial", command=self.generate_trial).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Reset", command=self.reset_params).pack(side=tk.LEFT, padx=5)
        
        # Right panel: Visualization
        right_panel = ttk.LabelFrame(main_frame, text="Trial Visualization", padding="10")
        right_panel.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        self.canvas_frame = ttk.Frame(right_panel)
        self.canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        # Info panel
        info_panel = ttk.LabelFrame(main_frame, text="Trial Information", padding="10")
        info_panel.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), padx=5, pady=5)
        
        self.info_text = tk.Text(info_panel, height=6, width=100)
        self.info_text.pack(fill=tk.BOTH, expand=True)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready. Set parameters and click 'Generate Trial'.")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), padx=5, pady=5)
    
    def generate_trial(self):
        """Generate a trial with current parameters."""
        try:
            # Get parameters
            rule = self.rule_var.get()
            mode = self.mode_var.get()
            batch_size = int(self.batch_size_var.get())
            seed = int(self.seed_var.get())
            long_delay = self.long_delay_var.get()
            long_response = self.long_response_var.get()
            long_stimulus = self.long_stimulus_var.get()
            long_fixation = self.long_fixation_var.get()
            long_all = self.long_all_var.get()
            
            # Parse stimulus coherence
            stim_coh_str = self.stim_coh_var.get()
            stim_coh_range = np.array([float(x.strip()) for x in stim_coh_str.split(",")])
            
            # Build config
            self.current_config = {
                'dt': 20,
                'rng': np.random.RandomState(seed),
                'n_eachring': 32,
                'rules': [rule],
                'rule_start': 65,
                'n_input': 66,
                'n_output': 33,
                'loss_type': 'xe',
                'sigma_x': 0.01,
                'in_out_mode': 'high_dim',
                'fixate_off': False,
                'task_info': True,
                'get_meta': True,
                'tau': 200,
                'alpha': 0.9,
                'easy_task': False,
            }
            
            # Select task function
            task_funcs = {
                'contextdelaydm1': contextdelaydm1,
                'contextdelaydm2': contextdelaydm2,
                'multidelaydm': multidelaydm,
            }
            
            if rule not in task_funcs:
                messagebox.showerror("Error", f"Unknown rule: {rule}")
                return
            
            task_func = task_funcs[rule]
            
            # Generate trial
            self.status_var.set("Generating trial...")
            self.root.update()
            
            self.trial = task_func(
                config=self.current_config,
                mode=mode,
                batch_size=batch_size,
                separate_input=False,
                label_strength=1.0,
                long_delay=long_delay,
                long_response=long_response,
                long_stimulus=long_stimulus,
                long_fixation=long_fixation,
                long_all=long_all,
            )
            
            # Update info
            self.update_info()
            
            # Visualize
            self.visualize_trial()
            
            self.status_var.set(f"Trial generated successfully. Trials shape: {self.trial.x.shape}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate trial:\n{str(e)}")
            self.status_var.set(f"Error: {str(e)}")
    
    def update_info(self):
        """Update information panel."""
        if self.trial is None:
            return
        
        info = f"""
Trial Information:
-----------------
Input shape: {self.trial.x.shape} (Time, Batch, Units)
Output shape: {self.trial.y.shape}
Max time: {self.trial.tdim_max} timesteps
Batch size: {self.trial.batch_size}
Number of preferences: {len(self.trial.pref)}

Task Config:
- dt: {self.current_config['dt']} ms
- n_input: {self.current_config['n_input']}
- n_output: {self.current_config['n_output']}
- Rule: {self.rule_var.get()}
- Mode: {self.mode_var.get()}
        """
        
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(1.0, info)
    
    def visualize_trial(self):
        """Visualize the trial."""
        if self.trial is None:
            return
        
        # Clear previous canvas
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()
        
        # Create figure
        fig = Figure(figsize=(8, 5), dpi=100)
        
        # Plot input activity
        ax1 = fig.add_subplot(2, 2, 1)
        input_data = self.trial.x[:, 0, :]  # First trial
        ax1.imshow(input_data.T, aspect='auto', cmap='viridis', interpolation='nearest')
        ax1.set_ylabel('Input Units')
        ax1.set_xlabel('Time')
        ax1.set_title('Input Activity (Trial 0)')
        
        # Plot output activity
        ax2 = fig.add_subplot(2, 2, 2)
        output_data = self.trial.y[:, 0, :]  # First trial
        ax2.imshow(output_data.T, aspect='auto', cmap='viridis', interpolation='nearest')
        ax2.set_ylabel('Output Units')
        ax2.set_xlabel('Time')
        ax2.set_title('Output Target (Trial 0)')
        
        # Plot input sum across units
        ax3 = fig.add_subplot(2, 2, 3)
        input_sum = np.sum(np.abs(self.trial.x[:, 0, :]), axis=1)
        ax3.plot(input_sum, linewidth=1)
        ax3.set_ylabel('Sum |Input|')
        ax3.set_xlabel('Time')
        ax3.set_title('Input Magnitude Over Time')
        ax3.grid(True, alpha=0.3)
        
        # Plot output locations
        ax4 = fig.add_subplot(2, 2, 4)
        y_locs = self.trial.y_loc[:, 0]  # First trial
        valid_idx = y_locs >= 0  # Only plot valid responses
        times = np.arange(len(y_locs))[valid_idx]
        locs = y_locs[valid_idx]
        ax4.scatter(times, locs, s=20, alpha=0.6)
        ax4.set_ylabel('Output Location (radians)')
        ax4.set_xlabel('Time')
        ax4.set_title('Output Location Over Time')
        ax4.set_ylim([0, 2*np.pi])
        ax4.grid(True, alpha=0.3)
        
        fig.tight_layout()
        
        # Embed in tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def reset_params(self):
        """Reset parameters to defaults."""
        self.rule_var.set("contextdelaydm1")
        self.mode_var.set("random")
        self.batch_size_var.set("32")
        self.seed_var.set("1003")
        self.long_delay_var.set("normal")
        self.long_response_var.set("normal")
        self.long_stimulus_var.set("normal")
        self.long_fixation_var.set("normal")
        self.long_all_var.set(False)
        self.stim_coh_var.set("0.08, 0.16, 0.32")
        
        # Clear visualization
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()
        
        self.info_text.delete(1.0, tk.END)
        self.status_var.set("Parameters reset to defaults.")


def main():
    root = tk.Tk()
    app = ContextDelayDMGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
