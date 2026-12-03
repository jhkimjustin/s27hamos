#!/usr/bin/env python3
"""
RIXS 2D Map Generator
======================
Generates a 2D RIXS map from multiple scans. Supports two y-axis modes:

  1. Emission Energy:   y = E_emission
  2. Energy Transfer:   y = E_incident - E_emission

Each scan is an energy scan (ascan) where each image corresponds to
a different reference energy for pixel-to-emission conversion.

TIFF naming convention:
  {spec_basename}_scan{N}_point{NNN}.tif

Workflow:
  1. Load SPEC file.
  2. Load TIFF folder.
  3. Enter first/last scan numbers.
  4. Select y-axis mode (Emission or Energy Transfer).
  5. Click "Generate 2D RIXS Map".
"""

import os
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg, NavigationToolbar2Tk
)
from matplotlib.gridspec import GridSpec
from PIL import Image


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def natural_key(text):
    return [
        int(c) if c.isdigit() else c.lower()
        for c in re.split(r'(\d+)', text)
    ]


def extract_scan_number_from_filename(filename, spec_basename=None):
    stem = os.path.splitext(filename)[0]
    if spec_basename:
        prefix = spec_basename.lower()
        if not stem.lower().startswith(prefix):
            return None
        remainder = stem[len(spec_basename):]
        m = re.match(r'_scan(\d+)(?:_|$)', remainder, re.IGNORECASE)
        if m:
            return int(m.group(1))
        return None
    m = re.search(r'_scan(\d+)_', stem, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.match(r'scan(\d+)_', stem, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def find_tiff_files_for_scan(folder, scan_number, spec_basename=None):
    files = []
    scan_file_counts = {}
    all_tiff = sorted(
        [f for f in os.listdir(folder)
         if f.lower().endswith(('.tif', '.tiff'))],
        key=natural_key
    )
    for f in all_tiff:
        sn = extract_scan_number_from_filename(f, spec_basename)
        if sn is not None:
            scan_file_counts[sn] = scan_file_counts.get(sn, 0) + 1
            if sn == scan_number:
                files.append(os.path.join(folder, f))
    files.sort(key=lambda p: natural_key(os.path.basename(p)))
    if not files:
        avail = sorted(scan_file_counts.keys())
        avail_str = ", ".join(
            f"{s}({scan_file_counts[s]})" for s in avail[:20]
        ) if avail else "(none)"
        raise FileNotFoundError(
            f"No TIFF for scan {scan_number}. Available: {avail_str}"
        )
    return files


def load_tiff_images(file_list):
    stack = []
    first_shape = None
    for path in file_list:
        img = Image.open(path)
        data = np.array(img, dtype=np.float64)
        if data.ndim != 2:
            raise ValueError(f"Not 2D: {os.path.basename(path)}")
        if first_shape is None:
            first_shape = data.shape
        elif data.shape != first_shape:
            raise ValueError(
                f"Shape mismatch: {os.path.basename(path)}"
            )
        stack.append(data)
    return stack


# ---------------------------------------------------------------------------
# SPEC parsing
# ---------------------------------------------------------------------------

def parse_spec_file_header(spec_filepath):
    o_lines = {}
    with open(spec_filepath, 'r') as f:
        for line in f:
            if line.startswith('#S '):
                break
            match = re.match(r'^#O(\d+)\s+(.*)', line.rstrip('\n'))
            if match:
                idx = int(match.group(1))
                o_lines[idx] = match.group(2)

    all_motors = []
    for idx in sorted(o_lines.keys()):
        content = o_lines[idx]
        if content.strip():
            names = re.split(r'\s{2,}', content.strip())
            names = [n.strip() for n in names if n.strip()]
            all_motors.extend(names)
    return all_motors


def _read_motor_from_scan(scan_lines, motor_name, motor_names):
    if not motor_names:
        return None
    try:
        abs_idx = motor_names.index(motor_name)
    except ValueError:
        return None
    p_group = abs_idx // 8
    p_offset = abs_idx % 8

    for sl in scan_lines:
        p_match = re.match(r'^#P(\d+)\s+(.*)', sl.strip())
        if p_match:
            if int(p_match.group(1)) == p_group:
                vals = p_match.group(2).strip().split()
                if len(vals) > p_offset:
                    try:
                        return float(vals[p_offset])
                    except ValueError:
                        pass
    return None


def parse_spec_scan(spec_filepath, scan_number, motor_names=None):
    if not os.path.isfile(spec_filepath):
        raise FileNotFoundError(f"Not found: {spec_filepath}")

    with open(spec_filepath, 'r') as f:
        lines = f.readlines()

    scan_start = None
    for i, line in enumerate(lines):
        if line.startswith('#S '):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    if int(parts[1]) == scan_number:
                        scan_start = i
                        break
                except ValueError:
                    continue

    if scan_start is None:
        raise ValueError(f"Scan #{scan_number} not found.")

    scan_lines = []
    for i in range(scan_start, len(lines)):
        if i > scan_start and lines[i].startswith('#S '):
            break
        scan_lines.append(lines[i])

    header = {'raw_S': scan_lines[0].strip()}

    s_parts = scan_lines[0].strip().split()
    if len(s_parts) >= 8:
        header['scan_type'] = s_parts[2]
        if s_parts[2].lower() == 'ascan':
            header['scan_motor'] = s_parts[3]
            try:
                header['scan_start'] = float(s_parts[4])
                header['scan_end'] = float(s_parts[5])
                header['scan_steps'] = int(float(s_parts[6]))
                header['count_time'] = float(s_parts[7])
            except ValueError:
                pass

    for sl in scan_lines:
        sl_s = sl.strip()
        if sl_s.startswith('#B '):
            m = re.match(r'#B\s+(\S+)\s*=\s*(\S+)', sl_s)
            if m:
                header[m.group(1)] = m.group(2)

    if motor_names:
        mmonoe = _read_motor_from_scan(
            scan_lines, 'MMonoE', motor_names
        )
        if mmonoe is not None:
            header['incident_energy_keV'] = mmonoe

    col_labels = None
    label_line_idx = None
    for i, sl in enumerate(scan_lines):
        if sl.startswith('#L '):
            col_labels = sl[3:].strip().split()
            label_line_idx = i
            break

    if col_labels is None:
        raise ValueError(f"No #L in scan #{scan_number}.")

    if 'i2' not in col_labels:
        raise ValueError(f"'i2' not in scan #{scan_number}.")

    e_idx = 0
    i2_idx = col_labels.index('i2')
    header['energy_col_name'] = col_labels[0]
    header['column_labels'] = col_labels

    e_vals, i2_vals = [], []
    for i in range(label_line_idx + 1, len(scan_lines)):
        sl = scan_lines[i].strip()
        if not sl or sl.startswith('#'):
            continue
        parts = sl.split()
        if len(parts) <= max(e_idx, i2_idx):
            continue
        try:
            e_vals.append(float(parts[e_idx]))
            i2_vals.append(float(parts[i2_idx]))
        except (ValueError, IndexError):
            continue

    if not e_vals:
        raise ValueError(f"No data in scan #{scan_number}.")

    return np.array(e_vals), np.array(i2_vals), header


# ---------------------------------------------------------------------------
# Spectrum computation
# ---------------------------------------------------------------------------

def compute_emission_energy(Eb, Ea_ref, Pr, Ps, RC, pixels):
    if Ea_ref == 0:
        raise ValueError("Ea_ref = 0.")
    ratio = Eb / Ea_ref
    if ratio > 1.0:
        raise ValueError(f"Eb/Ea_ref = {ratio:.6f} > 1.")
    TA = np.degrees(np.arccos(ratio))
    RA = RC * np.cos(np.radians(TA))
    x = pixels - Pr
    TAx = TA + np.degrees(np.arctan((-x * Ps) / (2.0 * RA)))
    cos_t = np.cos(np.radians(TAx))
    if np.any(np.isclose(cos_t, 0.0)):
        raise ValueError("cos(TAx) = 0.")
    return (Eb / cos_t) * 1000.0


def bin_spectrum_linear(energies_meV, intensities, bin_step,
                        weights=None):
    if bin_step <= 0 or len(energies_meV) == 0:
        return np.array([]), np.array([]), None

    e_min, e_max = np.min(energies_meV), np.max(energies_meV)
    si = int(np.floor(e_min / bin_step))
    ei = int(np.ceil(e_max / bin_step))
    centers = np.arange(si, ei + 1, dtype=float) * bin_step
    nb = len(centers)
    sm = np.zeros(nb)
    fr = np.zeros(nb)
    i2f = np.zeros(nb) if weights is not None else None

    for k, E in enumerate(energies_meV):
        x = E / bin_step
        i0g = int(np.floor(x))
        frac = x - i0g
        i0 = i0g - si
        i1 = i0 + 1
        I = intensities[k]
        if 0 <= i0 < nb:
            sm[i0] += I * (1 - frac)
            fr[i0] += (1 - frac)
            if weights is not None:
                i2f[i0] += weights[k] * (1 - frac)
        if 0 <= i1 < nb:
            sm[i1] += I * frac
            fr[i1] += frac
            if weights is not None:
                i2f[i1] += weights[k] * frac

    norm = np.divide(sm, fr, out=np.zeros_like(sm), where=fr > 0)
    i2n = None
    if weights is not None:
        i2n = np.divide(
            sm, i2f, out=np.zeros_like(sm), where=i2f > 0
        )
    return centers, norm, i2n


def compute_merged_spectrum(
    images, scan_energies_eV, i2_values,
    Eb, Pr, Ps, RC, DL, DR, axis,
    pmin, pmax, eff_pix, bin_step, count_time
):
    """Compute merged spectrum using per-image energy conversion."""
    all_e, all_i, all_w = [], [], []

    for i, img in enumerate(images):
        if axis == 0:
            prof = img[DL:DR + 1, :].sum(axis=0)
        else:
            prof = img[:, DL:DR + 1].sum(axis=1)

        prof_c = prof[pmin:pmax + 1].astype(float)

        em = compute_emission_energy(
            Eb, scan_energies_eV[i], Pr, Ps, RC, eff_pix
        )

        all_e.append(em)
        all_i.append(prof_c)
        all_w.append(
            np.full(len(eff_pix), i2_values[i], dtype=float)
        )

    all_e = np.concatenate(all_e)
    all_i = np.concatenate(all_i)
    all_w = np.concatenate(all_w)

    centers, cnt_norm, i2_norm = bin_spectrum_linear(
        all_e, all_i, bin_step, weights=all_w
    )

    if i2_norm is not None:
        mi2 = float(np.mean(i2_values))
        if mi2 > 0 and count_time > 0:
            spectrum = i2_norm * mi2 / count_time
        else:
            spectrum = i2_norm
    else:
        spectrum = cnt_norm

    return centers, spectrum


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class RIXS2DMapGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("RIXS 2D Map Generator")
        self.root.geometry("1500x950")
        self.root.minsize(1100, 750)

        self.spec_file_path = None
        self.spec_basename = None
        self.tiff_folder_path = None
        self.motor_names = []

        self.results = []
        self.rixs_map = None
        self.emission_axis_meV = None
        self.incident_axis_eV = None

        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=0)
        self.root.columnconfigure(1, weight=1)

        self._build_controls()
        self._build_plot()

    # ------------------------------------------------------------------
    def _build_controls(self):
        ctrl = ttk.Frame(self.root, padding=10)
        ctrl.grid(row=0, column=0, sticky="ns")
        ctrl.columnconfigure(0, weight=0)
        ctrl.columnconfigure(1, weight=1)

        self.entries = {}
        params = [
            ("Eb (eV)", "8981.0"),
            ("Pr (pixel)", "75"),
            ("Ps (mm)", "0.021"),
            ("RC (mm)", "1000.0"),
            ("Ds (mm)", "1.3"),
            ("DL (pixel)", "10"),
            ("DR (pixel)", "40"),
            ("Dispersive axis: 0=x, 1=y", "0"),
            ("Final bin step (meV)", "10"),
            ("First scan number", ""),
            ("Last scan number", ""),
            ("Counting time per image (s)", "1.0"),
        ]

        for i, (label, default) in enumerate(params):
            ttk.Label(ctrl, text=label).grid(
                row=i, column=0, sticky="w", pady=3, padx=(0, 8)
            )
            ent = ttk.Entry(ctrl, width=18)
            ent.insert(0, default)
            ent.grid(row=i, column=1, sticky="ew", pady=3)
            self.entries[label] = ent

        row = len(params)

        # Y-axis mode
        ttk.Label(ctrl, text="Y-axis mode").grid(
            row=row, column=0, sticky="w", pady=3, padx=(0, 8)
        )
        self.yaxis_var = tk.StringVar(value="energy_transfer")
        ttk.Combobox(
            ctrl, textvariable=self.yaxis_var, width=16,
            values=["emission", "energy_transfer"],
            state="readonly"
        ).grid(row=row, column=1, sticky="ew", pady=3)
        row += 1

        # Colormap
        ttk.Label(ctrl, text="Colormap").grid(
            row=row, column=0, sticky="w", pady=3, padx=(0, 8)
        )
        self.cmap_var = tk.StringVar(value="viridis")
        ttk.Combobox(
            ctrl, textvariable=self.cmap_var, width=16,
            values=["viridis", "inferno", "magma", "plasma",
                    "hot", "coolwarm", "jet", "Spectral",
                    "RdYlBu", "RdBu", "seismic"],
            state="readonly"
        ).grid(row=row, column=1, sticky="ew", pady=3)
        row += 1

        # Intensity scale
        ttk.Label(ctrl, text="Intensity scale").grid(
            row=row, column=0, sticky="w", pady=3, padx=(0, 8)
        )
        self.scale_var = tk.StringVar(value="linear")
        ttk.Combobox(
            ctrl, textvariable=self.scale_var, width=16,
            values=["linear", "log", "sqrt"], state="readonly"
        ).grid(row=row, column=1, sticky="ew", pady=3)
        row += 1

        # Percentile clipping
        ttk.Label(ctrl, text="Color pct low (%)").grid(
            row=row, column=0, sticky="w", pady=3, padx=(0, 8)
        )
        self.pct_lo = tk.DoubleVar(value=1.0)
        ttk.Entry(ctrl, textvariable=self.pct_lo, width=18).grid(
            row=row, column=1, sticky="ew", pady=3
        )
        row += 1

        ttk.Label(ctrl, text="Color pct high (%)").grid(
            row=row, column=0, sticky="w", pady=3, padx=(0, 8)
        )
        self.pct_hi = tk.DoubleVar(value=99.0)
        ttk.Entry(ctrl, textvariable=self.pct_hi, width=18).grid(
            row=row, column=1, sticky="ew", pady=3
        )
        row += 1

        # Y-axis unit
        ttk.Label(ctrl, text="Y-axis unit").grid(
            row=row, column=0, sticky="w", pady=3, padx=(0, 8)
        )
        self.y_unit = tk.StringVar(value="eV")
        ttk.Combobox(
            ctrl, textvariable=self.y_unit, width=16,
            values=["meV", "eV"], state="readonly"
        ).grid(row=row, column=1, sticky="ew", pady=3)
        row += 1

        # Incident unit
        ttk.Label(ctrl, text="Incident unit").grid(
            row=row, column=0, sticky="w", pady=3, padx=(0, 8)
        )
        self.inc_unit = tk.StringVar(value="eV")
        ttk.Combobox(
            ctrl, textvariable=self.inc_unit, width=16,
            values=["eV", "keV"], state="readonly"
        ).grid(row=row, column=1, sticky="ew", pady=3)
        row += 1

        # Status
        self.base_var = tk.StringVar(value="SPEC basename: (none)")
        ttk.Label(
            ctrl, textvariable=self.base_var,
            foreground="darkgreen", wraplength=350
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=2)
        row += 1

        self.spec_var = tk.StringVar(value="(no SPEC)")
        ttk.Label(
            ctrl, textvariable=self.spec_var, wraplength=350
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=2)
        row += 1

        self.tiff_var = tk.StringVar(value="(no TIFF folder)")
        ttk.Label(
            ctrl, textvariable=self.tiff_var, wraplength=350
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=2)
        row += 1

        # Buttons
        bf = ttk.Frame(ctrl)
        bf.grid(row=row, column=0, columnspan=2, sticky="ew", pady=4)
        bf.columnconfigure(0, weight=1)
        bf.columnconfigure(1, weight=1)

        ttk.Button(
            bf, text="1. Load SPEC", command=self._load_spec
        ).grid(row=0, column=0, sticky="ew", padx=2, pady=2)
        ttk.Button(
            bf, text="2. Load TIFF Folder", command=self._load_tiff
        ).grid(row=0, column=1, sticky="ew", padx=2, pady=2)
        ttk.Button(
            bf, text="Generate 2D RIXS Map", command=self._generate
        ).grid(row=1, column=0, columnspan=2, sticky="ew", padx=2, pady=2)
        ttk.Button(
            bf, text="Replot", command=self._replot
        ).grid(row=2, column=0, columnspan=2, sticky="ew", padx=2, pady=2)
        ttk.Button(
            bf, text="Save Map Data", command=self._save_data
        ).grid(row=3, column=0, sticky="ew", padx=2, pady=2)
        ttk.Button(
            bf, text="Save Figure", command=self._save_fig
        ).grid(row=3, column=1, sticky="ew", padx=2, pady=2)
        ttk.Button(
            bf, text="TIFF Diagnostics", command=self._diag
        ).grid(row=4, column=0, columnspan=2, sticky="ew", padx=2, pady=2)
        row += 1

        # Log
        self.logbox = tk.Text(ctrl, width=48, height=14)
        self.logbox.grid(
            row=row, column=0, columnspan=2, sticky="nsew", pady=8
        )
        sb = ttk.Scrollbar(
            ctrl, orient="vertical", command=self.logbox.yview
        )
        sb.grid(row=row, column=2, sticky="ns")
        self.logbox.configure(yscrollcommand=sb.set)
        ctrl.rowconfigure(row, weight=1)

    # ------------------------------------------------------------------
    def _build_plot(self):
        pf = ttk.Frame(self.root, padding=10)
        pf.grid(row=0, column=1, sticky="nsew")
        pf.rowconfigure(0, weight=1)
        pf.rowconfigure(1, weight=0)
        pf.columnconfigure(0, weight=1)

        cf = ttk.Frame(pf)
        cf.grid(row=0, column=0, sticky="nsew")
        cf.rowconfigure(0, weight=1)
        cf.columnconfigure(0, weight=1)

        tf = ttk.Frame(pf)
        tf.grid(row=1, column=0, sticky="ew")

        self.fig = plt.figure(figsize=(10, 8))
        self.gs = GridSpec(
            1, 2, figure=self.fig,
            width_ratios=[20, 1], wspace=0.05
        )
        self.ax_map = self.fig.add_subplot(self.gs[0, 0])
        self.ax_cb = self.fig.add_subplot(self.gs[0, 1])
        self.ax_map.set_title("2D RIXS Map")

        self.canvas = FigureCanvasTkAgg(self.fig, master=cf)
        self.canvas.get_tk_widget().grid(
            row=0, column=0, sticky="nsew"
        )
        self.toolbar = NavigationToolbar2Tk(self.canvas, tf)
        self.toolbar.update()

    # ------------------------------------------------------------------
    def log(self, msg):
        self.logbox.insert(tk.END, msg + "\n")
        self.logbox.see(tk.END)
        self.root.update_idletasks()

    def get_float(self, k):
        return float(self.entries[k].get())

    def get_int(self, k):
        return int(float(self.entries[k].get()))

    def set_entry(self, k, v, fmt=None):
        if k not in self.entries:
            return
        t = str(v) if fmt is None else fmt.format(v)
        self.entries[k].delete(0, tk.END)
        self.entries[k].insert(0, t)

    # ------------------------------------------------------------------
    def _load_spec(self):
        path = filedialog.askopenfilename(
            title="Select SPEC file",
            filetypes=[("All", "*.*"), ("SPEC", "*.spec *.dat")]
        )
        if not path:
            return

        self.spec_file_path = path
        self.spec_basename = os.path.splitext(
            os.path.basename(path)
        )[0]

        try:
            self.motor_names = parse_spec_file_header(path)
        except Exception:
            self.motor_names = []

        self.spec_var.set(f"SPEC: {os.path.basename(path)}")
        self.base_var.set(
            f"Basename: '{self.spec_basename}' "
            f"(filter: {self.spec_basename}_scan*)"
        )

        self.log("=" * 60)
        self.log(f"SPEC: {path}")
        self.log(f"Basename: '{self.spec_basename}'")
        self.log(f"Motors: {len(self.motor_names)}")

        if self.motor_names:
            for mn in ['MMonoE', 'merixE']:
                try:
                    idx = self.motor_names.index(mn)
                    self.log(
                        f"  {mn} at #P{idx // 8} pos {idx % 8}"
                    )
                except ValueError:
                    self.log(f"  WARNING: '{mn}' not found!")

        fs = self.entries["First scan number"].get().strip()
        if fs:
            try:
                _, _, hdr = parse_spec_scan(
                    path, int(fs), self.motor_names
                )
                self._apply_hdr(hdr)
            except Exception:
                pass

        if not self.tiff_folder_path:
            d = os.path.dirname(path)
            for sfx in ['TIF', '_TIF', 'tif', '_tif']:
                c = os.path.join(d, self.spec_basename + sfx)
                if os.path.isdir(c):
                    self.tiff_folder_path = c
                    self.tiff_var.set(f"TIFF: {c}")
                    self.log(f"Auto TIFF: {c}")
                    break

    # ------------------------------------------------------------------
    def _load_tiff(self):
        if not self.spec_basename:
            messagebox.showwarning("SPEC First", "Load SPEC first.")
            return
        ini = None
        if self.spec_file_path:
            ini = os.path.dirname(self.spec_file_path)
        folder = filedialog.askdirectory(
            title="TIFF folder", initialdir=ini
        )
        if not folder:
            return
        self.tiff_folder_path = folder
        self.tiff_var.set(f"TIFF: {folder}")
        n = len([
            f for f in os.listdir(folder)
            if f.lower().endswith(('.tif', '.tiff'))
        ])
        self.log(f"TIFF: {folder} ({n} files)")

    # ------------------------------------------------------------------
    def _apply_hdr(self, hdr):
        mapping = {
            'Analyzer_EB_keV': ("Eb (eV)", 1000.0),
            'Rowland_Radius_m': ("RC (mm)", 1.0),
            'Center_x_pixel': ("Pr (pixel)", 1.0),
            'Analyzer_Crystal_Size_mm': ("Ds (mm)", 1.0),
            'Lambda_Strip_Size_mm': ("Ps (mm)", 1.0),
        }
        up = []
        for sk, (gk, sc) in mapping.items():
            if sk in hdr:
                try:
                    v = float(hdr[sk]) * sc
                    self.set_entry(gk, v, "{:.6f}")
                    up.append(f"{gk}={v:.4f}")
                except ValueError:
                    pass
        for sk, gk in [
            ('Low_y_pixel', "DL (pixel)"),
            ('High_y_pixel', "DR (pixel)"),
        ]:
            if sk in hdr:
                try:
                    v = int(round(float(hdr[sk])))
                    self.set_entry(gk, v)
                    up.append(f"{gk}={v}")
                except ValueError:
                    pass
        if 'count_time' in hdr:
            try:
                ct = float(hdr['count_time'])
                self.set_entry(
                    "Counting time per image (s)", ct, "{:.6f}"
                )
                up.append(f"ct={ct}")
            except ValueError:
                pass
        if up:
            self.log("From #B/#S: " + ", ".join(up))

    # ------------------------------------------------------------------
    def _diag(self):
        if not self.tiff_folder_path:
            messagebox.showwarning("No TIFF", "Load TIFF first.")
            return
        folder = self.tiff_folder_path
        all_t = sorted(
            [f for f in os.listdir(folder)
             if f.lower().endswith(('.tif', '.tiff'))],
            key=natural_key
        )
        self.log("=" * 60)
        self.log(f"TIFF DIAG: {len(all_t)} files, "
                 f"filter='{self.spec_basename}'")
        mc = {}
        sk = 0
        for f in all_t:
            sn = extract_scan_number_from_filename(
                f, self.spec_basename
            )
            if sn is not None:
                mc[sn] = mc.get(sn, 0) + 1
            else:
                sk += 1
        self.log(f"Matched: {sum(mc.values())}, Skipped: {sk}")
        for f in all_t[:15]:
            sn = extract_scan_number_from_filename(
                f, self.spec_basename
            )
            self.log(f"  {f} -> {sn}{' SKIP' if sn is None else ''}")
        self.log("Scans: " + ", ".join(
            f"{s}({mc[s]})" for s in sorted(mc.keys())[:30]
        ))
        self.log("=" * 60)

    # ------------------------------------------------------------------
    # Generate 2D map
    # ------------------------------------------------------------------

    def _generate(self):
        if not self.spec_file_path:
            messagebox.showwarning("No SPEC", "Load SPEC first.")
            return
        if not self.tiff_folder_path:
            messagebox.showwarning("No TIFF", "Load TIFF first.")
            return

        try:
            Eb = self.get_float("Eb (eV)")
            Pr = self.get_float("Pr (pixel)")
            Ps = self.get_float("Ps (mm)")
            RC = self.get_float("RC (mm)")
            Ds = self.get_float("Ds (mm)")
            DL = self.get_int("DL (pixel)")
            DR = self.get_int("DR (pixel)")
            axis = self.get_int("Dispersive axis: 0=x, 1=y")
            bs = self.get_float("Final bin step (meV)")
            s0 = self.get_int("First scan number")
            s1 = self.get_int("Last scan number")
            ct = self.get_float("Counting time per image (s)")

            if s0 > s1:
                raise ValueError("First > Last scan.")
            if Ps <= 0 or Ds <= 0 or RC <= 0:
                raise ValueError("Ps, Ds, RC > 0.")
            if DL > DR:
                raise ValueError("DL <= DR.")
            if axis not in (0, 1):
                raise ValueError("Axis 0 or 1.")
            if bs <= 0 or ct <= 0:
                raise ValueError("Bin step, count time > 0.")
        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
            return

        self.log("=" * 60)
        self.log(f"Generating 2D map: scans {s0}-{s1}")

        # Sample image for dimensions
        try:
            sf = find_tiff_files_for_scan(
                self.tiff_folder_path, s0, self.spec_basename
            )
            si = load_tiff_images(sf[:1])[0]
        except Exception as e:
            messagebox.showerror("TIFF Error", str(e))
            return

        mx = (si.shape[1] - 1) if axis == 0 else (si.shape[0] - 1)
        hw = int(round(Ds / Ps))
        pc0 = max(0, int(round(Pr)) - hw)
        pc1 = min(mx, int(round(Pr)) + hw)
        if pc0 > pc1:
            messagebox.showerror("Error", "Region invalid.")
            return

        eff = np.arange(pc0, pc1 + 1, dtype=float)

        self.log(f"Shape: {si.shape}, Region: [{pc0},{pc1}]")

        # Process scans
        self.results = []
        skipped = []
        hdr_done = False

        for sn in range(s0, s1 + 1):
            try:
                ek, i2, hdr = parse_spec_scan(
                    self.spec_file_path, sn, self.motor_names
                )
            except ValueError as e:
                skipped.append((sn, str(e)))
                continue
            except Exception as e:
                skipped.append((sn, f"SPEC: {e}"))
                continue

            if len(ek) == 0:
                skipped.append((sn, "No data"))
                continue

            if not hdr_done:
                self._apply_hdr(hdr)
                hdr_done = True
                try:
                    Eb = self.get_float("Eb (eV)")
                    Pr = self.get_float("Pr (pixel)")
                    Ps = self.get_float("Ps (mm)")
                    RC = self.get_float("RC (mm)")
                except ValueError:
                    pass

            se = ek * 1000.0  # keV -> eV

            # Incident energy from #P (MMonoE)
            if 'incident_energy_keV' in hdr:
                inc_eV = hdr['incident_energy_keV'] * 1000.0
            else:
                inc_eV = float(np.mean(se))

            try:
                tf = find_tiff_files_for_scan(
                    self.tiff_folder_path, sn, self.spec_basename
                )
                imgs = load_tiff_images(tf)
            except FileNotFoundError:
                skipped.append((sn, "No TIFF"))
                continue
            except Exception as e:
                skipped.append((sn, f"TIFF: {e}"))
                continue

            if len(imgs) != len(se):
                skipped.append((
                    sn,
                    f"imgs({len(imgs)}) != pts({len(se)})"
                ))
                continue

            self.log(
                f"  Scan {sn}: {len(imgs)} imgs, "
                f"Ei={inc_eV:.2f} eV"
            )

            try:
                ea, sp = compute_merged_spectrum(
                    imgs, se, i2, Eb, Pr, Ps, RC,
                    DL, DR, axis, pc0, pc1, eff, bs, ct
                )
            except Exception as e:
                skipped.append((sn, f"Compute: {e}"))
                continue

            self.results.append({
                'scan': sn,
                'inc_eV': inc_eV,
                'em_meV': ea,
                'spectrum': sp,
            })

        if skipped:
            self.log(f"\nSkipped {len(skipped)}:")
            for sn, r in skipped:
                self.log(f"  {sn}: {r}")

        if not self.results:
            messagebox.showerror("No Data", "No scans processed.")
            return

        # Build 2D map
        self.results.sort(key=lambda r: r['inc_eV'])

        ref_em = self.results[0]['em_meV']
        n_em = len(ref_em)
        n_inc = len(self.results)

        self.emission_axis_meV = ref_em
        self.incident_axis_eV = np.array(
            [r['inc_eV'] for r in self.results]
        )

        self.rixs_map = np.zeros((n_em, n_inc), dtype=float)
        for j, res in enumerate(self.results):
            sp = res['spectrum']
            n = min(len(sp), n_em)
            self.rixs_map[:n, j] = sp[:n]

        self.log(
            f"\n2D map: {n_em} emission x {n_inc} incident"
        )
        self.log(
            f"Ei: {self.incident_axis_eV.min():.2f} - "
            f"{self.incident_axis_eV.max():.2f} eV"
        )
        self.log(
            f"Em: {self.emission_axis_meV.min() / 1000:.4f} - "
            f"{self.emission_axis_meV.max() / 1000:.4f} eV"
        )
        self.log("=" * 60)

        self._replot()

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------

    @staticmethod
    def _edges(centers):
        if len(centers) < 2:
            return np.array([centers[0] - 0.5, centers[0] + 0.5])
        e = np.empty(len(centers) + 1)
        for i in range(len(centers) - 1):
            e[i + 1] = 0.5 * (centers[i] + centers[i + 1])
        e[0] = centers[0] - (e[1] - centers[0])
        e[-1] = centers[-1] + (centers[-1] - e[-2])
        return e

    def _replot(self):
        if self.rixs_map is None:
            messagebox.showwarning("No Map", "Generate first.")
            return

        ymode = self.yaxis_var.get()
        cmap = self.cmap_var.get()
        scale = self.scale_var.get()
        plo = self.pct_lo.get()
        phi = self.pct_hi.get()
        yu = self.y_unit.get()
        iu = self.inc_unit.get()

        # Prepare display map
        dm = self.rixs_map.copy()

        if scale == "log":
            dm = np.where(dm > 0, np.log10(dm + 1), 0)
        elif scale == "sqrt":
            dm = np.sqrt(np.maximum(dm, 0))

        vv = dm[dm > 0]
        if vv.size > 0:
            vmin = np.percentile(vv, plo)
            vmax = np.percentile(vv, phi)
        else:
            vmin, vmax = 0, 1
        if np.isclose(vmin, vmax):
            vmax = vmin + 1

        # Incident axis
        inc = (self.incident_axis_eV / 1000.0
               if iu == "keV" else self.incident_axis_eV)
        inc_label = f"Incident Energy ({iu})"

        # Y-axis: emission or energy transfer
        if ymode == "energy_transfer":
            em_eV = self.emission_axis_meV / 1000.0

            all_et_min = float('inf')
            all_et_max = float('-inf')
            for j in range(len(self.incident_axis_eV)):
                et = self.incident_axis_eV[j] - em_eV
                all_et_min = min(all_et_min, et.min())
                all_et_max = max(all_et_max, et.max())

            bs_eV = abs(self.emission_axis_meV[1] -
                        self.emission_axis_meV[0]) / 1000.0 \
                if len(self.emission_axis_meV) > 1 else 0.01
            et_axis = np.arange(
                np.floor(all_et_min / bs_eV) * bs_eV,
                np.ceil(all_et_max / bs_eV) * bs_eV + bs_eV / 2,
                bs_eV
            )
            n_et = len(et_axis)

            dm_et = np.zeros((n_et, len(self.incident_axis_eV)))

            for j in range(len(self.incident_axis_eV)):
                et_col = self.incident_axis_eV[j] - em_eV
                spectrum_col = dm[:, j]

                sort_idx = np.argsort(et_col)
                et_sorted = et_col[sort_idx]
                sp_sorted = spectrum_col[sort_idx]

                dm_et[:, j] = np.interp(
                    et_axis, et_sorted, sp_sorted,
                    left=0, right=0
                )

            dm = dm_et

            vv = dm[dm > 0]
            if vv.size > 0:
                vmin = np.percentile(vv, plo)
                vmax = np.percentile(vv, phi)
            else:
                vmin, vmax = 0, 1
            if np.isclose(vmin, vmax):
                vmax = vmin + 1

            if yu == "meV":
                y_axis = et_axis * 1000.0
                y_label = "Energy Transfer (meV)"
            else:
                y_axis = et_axis
                y_label = "Energy Transfer (eV)"

        else:
            if yu == "eV":
                y_axis = self.emission_axis_meV / 1000.0
            else:
                y_axis = self.emission_axis_meV
            y_label = f"Emission Energy ({yu})"

        # Scale label
        sl = (r"$\log_{10}(I+1)$" if scale == "log"
              else r"$\sqrt{I}$" if scale == "sqrt"
              else "Intensity")

        # Plot
        self.ax_map.clear()
        self.ax_cb.clear()

        if len(inc) > 1 and len(y_axis) > 1:
            ie = self._edges(inc)
            ye = self._edges(y_axis)
            im = self.ax_map.pcolormesh(
                ie, ye, dm,
                cmap=cmap, vmin=vmin, vmax=vmax, shading='flat'
            )
        else:
            im = self.ax_map.imshow(
                dm, cmap=cmap, vmin=vmin, vmax=vmax,
                aspect='auto', origin='lower',
                extent=[inc[0], inc[-1], y_axis[0], y_axis[-1]]
            )

        self.fig.colorbar(im, cax=self.ax_cb)
        self.ax_cb.set_ylabel(sl, fontsize=9)

        self.ax_map.set_xlabel(inc_label)
        self.ax_map.set_ylabel(y_label)

        mode_str = ("Energy Transfer" if ymode == "energy_transfer"
                    else "Emission Energy")
        self.ax_map.set_title(
            f"2D RIXS Map — {mode_str} "
            f"({len(self.incident_axis_eV)} scans)"
        )

        self.fig.tight_layout(pad=2.0)
        self.canvas.draw()
        self.log(f"Plot updated ({ymode} mode).")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def _save_data(self):
        if self.rixs_map is None:
            messagebox.showwarning("No Map", "Generate first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save map data",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("NumPy", "*.npz")]
        )
        if not path:
            return
        try:
            if path.lower().endswith('.npz'):
                np.savez(
                    path,
                    rixs_map=self.rixs_map,
                    emission_meV=self.emission_axis_meV,
                    incident_eV=self.incident_axis_eV
                )
                self.log(f"Saved npz: {path}")
            else:
                ne, ni = self.rixs_map.shape
                with open(path, 'w') as f:
                    hdr = ["EmissionEnergy_meV"] + [
                        f"{e:.4f}" for e in self.incident_axis_eV
                    ]
                    f.write(",".join(hdr) + "\n")
                    for i in range(ne):
                        row = [f"{self.emission_axis_meV[i]:.4f}"]
                        row += [
                            f"{self.rixs_map[i, j]:.6e}"
                            for j in range(ni)
                        ]
                        f.write(",".join(row) + "\n")
                self.log(f"Saved CSV: {path} ({ne}x{ni})")
        except Exception as e:
            messagebox.showerror("Save Error", str(e))

    def _save_fig(self):
        if self.rixs_map is None:
            messagebox.showwarning("No Map", "Generate first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save Figure", defaultextension=".png",
            filetypes=[
                ("PNG", "*.png"), ("PDF", "*.pdf"),
                ("SVG", "*.svg"), ("EPS", "*.eps"),
            ]
        )
        if not path:
            return
        try:
            self.fig.savefig(path, dpi=300, bbox_inches='tight')
            self.log(f"Saved figure: {path}")
        except Exception as e:
            messagebox.showerror("Save Error", str(e))


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = RIXS2DMapGUI(root)
    root.mainloop()
