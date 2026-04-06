#!/usr/bin/env python3
"""
3D Part Dimension Extractor
============================
Supported formats: STL, OBJ, PLY, 3MF, OFF, STEP/STP
NOT supported:     SLDPRT, SLDASM (export from SolidWorks as STL first)

USAGE:
  python3 measurements.py <part_name> <file1> <file2> ...

EXAMPLES:
  python3 measurements.py "DHT11"      /path/to/KY-015.step
  python3 measurements.py "BO_Wheel"   /path/to/wheel.stl /path/to/motor.stl
  python3 measurements.py "ESP32"      /path/to/esp32/*.stl

  # To see all parts measured so far:
  python3 measurements.py --list

Results saved to: ~/part_measurements.txt
"""

import os, sys, re, struct, json, zipfile, math
import xml.etree.ElementTree as ET
import numpy as np
from datetime import datetime

HOME       = os.path.expanduser("~")
OUTPUT_TXT = os.path.join(HOME, "part_measurements.txt")
OUTPUT_JSON= os.path.join(HOME, "part_measurements.json")

# ─────────────────────────────────────────────────────────────
# PARSERS
# ─────────────────────────────────────────────────────────────

def parse_stl(path):
    with open(path, 'rb') as f:
        data = f.read()
    # Try ASCII first
    try:
        text = data.decode('utf-8', errors='ignore')
        if 'vertex' in text:
            verts = []
            for line in text.splitlines():
                line = line.strip()
                if line.startswith('vertex'):
                    p = line.split()
                    if len(p) >= 4:
                        verts.append((float(p[1]), float(p[2]), float(p[3])))
            if verts:
                return np.array(verts)
    except Exception:
        pass
    # Binary STL
    if len(data) < 84:
        raise ValueError("File too small for binary STL")
    n = struct.unpack_from('<I', data, 80)[0]
    verts = []
    off = 84
    for _ in range(n):
        off += 12  # skip normal
        for _ in range(3):
            x, y, z = struct.unpack_from('<fff', data, off)
            verts.append((x, y, z))
            off += 12
        off += 2
    return np.array(verts)


def parse_obj(path):
    verts = []
    with open(path, 'r', errors='ignore') as f:
        for line in f:
            if line.startswith('v '):
                p = line.split()
                if len(p) >= 4:
                    verts.append((float(p[1]), float(p[2]), float(p[3])))
    if not verts:
        raise ValueError("No vertices in OBJ")
    return np.array(verts)


def parse_step(path):
    """
    Parse STEP/STP (ISO-10303-21) ASCII format.
    Extracts all CARTESIAN_POINT entries — gives accurate bounding box.
    """
    with open(path, 'r', errors='ignore') as f:
        content = f.read()

    # Pattern: CARTESIAN_POINT('name',(x,y,z));
    pattern = r"CARTESIAN_POINT\('[^']*',\s*\(\s*(-?[\d.E+\-]+)\s*,\s*(-?[\d.E+\-]+)\s*,\s*(-?[\d.E+\-]+)\s*\)\s*\)"
    matches = re.findall(pattern, content, re.IGNORECASE)

    if not matches:
        raise ValueError("No CARTESIAN_POINT data found in STEP file. File may be binary STEP.")

    verts = np.array([(float(x), float(y), float(z)) for x, y, z in matches])
    return verts


def parse_ply(path):
    with open(path, 'rb') as f:
        data = f.read()
    lines, pos = [], 0
    while pos < len(data):
        end = data.index(b'\n', pos)
        lines.append(data[pos:end].decode('ascii', errors='ignore').strip())
        pos = end + 1
        if lines[-1] == 'end_header':
            break

    num_verts, is_bin_le, is_ascii, props = 0, False, False, []
    in_v = False
    for line in lines:
        if 'binary_little_endian' in line: is_bin_le = True
        elif 'format ascii' in line: is_ascii = True
        elif line.startswith('element vertex'):
            num_verts = int(line.split()[-1]); in_v = True
        elif line.startswith('element') and in_v: in_v = False
        elif line.startswith('property') and in_v:
            p = line.split(); props.append((p[1], p[2]))

    verts = []
    SIZES = {'float':4,'double':8,'int':4,'uint':4,'short':2,'ushort':2,
             'uchar':1,'char':1,'float32':4,'float64':8,'int32':4,'uint32':4}
    FMTS  = {'float':'f','double':'d','int':'i','uint':'I','short':'h','ushort':'H',
             'uchar':'B','char':'b','float32':'f','float64':'d','int32':'i','uint32':'I'}

    if is_ascii:
        past, cnt = False, 0
        for line in data.decode('ascii',errors='ignore').split('\n'):
            if line.strip() == 'end_header': past=True; continue
            if past and cnt < num_verts:
                p = line.strip().split()
                if len(p)>=3: verts.append((float(p[0]),float(p[1]),float(p[2]))); cnt+=1
    elif is_bin_le:
        row_size = sum(SIZES.get(t,4) for t,_ in props)
        xyz_off = []
        off = 0
        for t,n in props:
            if n in ('x','y','z'):
                xyz_off.append((n, off, FMTS.get(t,'f'), SIZES.get(t,4)))
            off += SIZES.get(t,4)
        for i in range(num_verts):
            row = data[pos+i*row_size : pos+i*row_size+row_size]
            pt = {}
            for name,o,fmt,sz in xyz_off:
                pt[name] = struct.unpack_from('<'+fmt, row, o)[0]
            if all(k in pt for k in 'xyz'):
                verts.append((pt['x'],pt['y'],pt['z']))
    return np.array(verts)


def parse_3mf(path):
    verts = []
    with zipfile.ZipFile(path,'r') as z:
        model_file = next((n for n in z.namelist()
                           if n.endswith('.model') or '3D/3dmodel' in n), None)
        if not model_file:
            raise ValueError("No model file inside 3MF")
        with z.open(model_file) as f:
            root = ET.parse(f).getroot()
        ns = root.tag.split('}')[0]+'}' if root.tag.startswith('{') else ''
        for v in root.iter(f'{ns}vertex'):
            verts.append((float(v.get('x',0)), float(v.get('y',0)), float(v.get('z',0))))
    return np.array(verts)


def parse_off(path):
    with open(path,'r',errors='ignore') as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]
    idx = 1 if lines[0].upper()=='OFF' else 0
    n = int(lines[idx].split()[0]); idx+=1
    verts = []
    for i in range(n):
        p = lines[idx+i].split()
        verts.append((float(p[0]),float(p[1]),float(p[2])))
    return np.array(verts)


PARSERS = {
    '.stl': parse_stl,
    '.obj': parse_obj,
    '.ply': parse_ply,
    '.3mf': parse_3mf,
    '.off': parse_off,
    '.step': parse_step,
    '.stp':  parse_step,
}

UNSUPPORTED = {
    '.sldprt': 'SolidWorks part file — open in SolidWorks → File → Save As → STL',
    '.sldasm': 'SolidWorks assembly — open in SolidWorks → File → Save As → STL',
    '.f3d':    'Fusion 360 archive — export from Fusion 360 as STL or STEP',
    '.f3z':    'Fusion 360 archive — export as STL or STEP',
    '.ipt':    'Inventor part — export as STL or STEP',
    '.iam':    'Inventor assembly — export as STL or STEP',
}

# ─────────────────────────────────────────────────────────────
# DIMENSIONS
# ─────────────────────────────────────────────────────────────

def get_dims(verts: np.ndarray):
    mins = verts.min(axis=0)
    maxs = verts.max(axis=0)
    size = maxs - mins
    max_dim = size.max()

    # Auto unit detection
    # STEP is always mm. STL/OBJ from SolidWorks/Fusion = mm.
    # Some tools export in meters (ROS packages).
    if max_dim < 0.5:
        unit = 'meters→mm'
        size_mm = size * 1000
    else:
        unit = 'mm'
        size_mm = size

    return {
        'x_mm': round(float(size_mm[0]), 2),
        'y_mm': round(float(size_mm[1]), 2),
        'z_mm': round(float(size_mm[2]), 2),
        'unit': unit,
        'verts': len(verts),
    }

# ─────────────────────────────────────────────────────────────
# STORAGE
# ─────────────────────────────────────────────────────────────

def load_json():
    if not os.path.exists(OUTPUT_JSON):
        return {}
    try:
        with open(OUTPUT_JSON,'r') as f:
            content = f.read().strip()
            if not content:
                return {}
            return json.loads(content)
    except (json.JSONDecodeError, Exception):
        return {}      # ← Fixed: return empty dict instead of crashing

def save_json(data):
    with open(OUTPUT_JSON,'w') as f:
        json.dump(data, f, indent=2)

def write_report(all_data):
    lines = []
    lines += [
        "=" * 65,
        "  ROBOT PARTS — 3D DIMENSION REPORT",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 65,
    ]
    for part, files in all_data.items():
        lines += [f"\n{'─'*65}", f"  PART: {part}", f"{'─'*65}"]
        for fpath, info in files.items():
            fname = os.path.basename(fpath)
            if 'error' in info:
                lines.append(f"  ✗ {fname}")
                lines.append(f"      {info['error']}")
            elif 'skip' in info:
                lines.append(f"  ⚠ {fname}  (skipped: {info['skip']})")
            else:
                d = info['dims']
                lines.append(f"  ✓ {fname}")
                lines.append(f"      {d['x_mm']:.1f} × {d['y_mm']:.1f} × {d['z_mm']:.1f} mm   "
                              f"({d['verts']:,} verts, unit: {d['unit']})")

        # Summary table for part
        ok = [(os.path.basename(fp), i['dims'])
              for fp,i in files.items() if 'dims' in i]
        if ok:
            lines.append(f"\n  ┌─ SUMMARY ─────────────────────────────────────────┐")
            for fname, d in ok:
                lines.append(f"  │  {fname:35s}  "
                              f"{d['x_mm']:.1f}×{d['y_mm']:.1f}×{d['z_mm']:.1f} mm")
            lines.append(f"  └────────────────────────────────────────────────────┘")

    lines += ["", "=" * 65, "  END OF REPORT", "=" * 65, ""]
    with open(OUTPUT_TXT, 'w') as f:
        f.write('\n'.join(lines))

# ─────────────────────────────────────────────────────────────
# MAIN PROCESSING
# ─────────────────────────────────────────────────────────────

def process_part(part_name: str, filepaths: list):
    print(f"\n{'='*55}")
    print(f"  Part: {part_name}   ({len(filepaths)} files)")
    print(f"{'='*55}")

    all_data = load_json()
    if part_name not in all_data:
        all_data[part_name] = {}

    for fp in filepaths:
        fname = os.path.basename(fp)
        ext   = os.path.splitext(fp)[1].lower()

        if not os.path.exists(fp):
            print(f"  ✗ NOT FOUND: {fp}")
            all_data[part_name][fp] = {'error': 'File not found'}
            continue

        # Check unsupported
        if ext in UNSUPPORTED:
            msg = UNSUPPORTED[ext]
            print(f"  ⚠ SKIP {fname}")
            print(f"       {msg}")
            all_data[part_name][fp] = {'skip': msg}
            continue

        if ext not in PARSERS:
            print(f"  ✗ UNKNOWN FORMAT: {fname} ({ext})")
            all_data[part_name][fp] = {'error': f'Unknown format {ext}'}
            continue

        mb = os.path.getsize(fp) / (1024*1024)
        print(f"\n  → {fname}  ({ext}, {mb:.2f} MB)")

        try:
            verts = PARSERS[ext](fp)
            dims  = get_dims(verts)
            all_data[part_name][fp] = {'dims': dims, 'fname': fname}
            print(f"     ✓  {dims['x_mm']:.1f} × {dims['y_mm']:.1f} × {dims['z_mm']:.1f} mm")
            print(f"     ✓  {dims['verts']:,} vertices  (unit: {dims['unit']})")
        except Exception as e:
            print(f"     ✗  ERROR: {e}")
            all_data[part_name][fp] = {'error': str(e), 'fname': fname}

    save_json(all_data)
    write_report(all_data)
    print(f"\n  ✓ Saved: {OUTPUT_TXT}")
    print(f"  ✓ JSON:  {OUTPUT_JSON}\n")


def list_parts():
    data = load_json()
    if not data:
        print("No parts measured yet.")
        return
    print(f"\n{'─'*55}")
    print("  Parts measured so far:")
    print(f"{'─'*55}")
    for part, files in data.items():
        ok  = sum(1 for i in files.values() if 'dims' in i)
        err = sum(1 for i in files.values() if 'error' in i)
        skp = sum(1 for i in files.values() if 'skip' in i)
        print(f"  {part:30s}  ✓{ok}  ✗{err}  ⚠{skp}")
    print(f"\n  Full report: {OUTPUT_TXT}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        list_parts()
        sys.exit(0)

    if sys.argv[1] == '--list':
        list_parts(); sys.exit(0)

    if len(sys.argv) < 3:
        print("Usage: python3 measurements.py <part_name> <file1> [file2 ...]")
        print("       python3 measurements.py --list")
        sys.exit(1)

    process_part(sys.argv[1], sys.argv[2:])