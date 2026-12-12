#!/usr/bin/env python
import sys
import traceback

print("Starting debug run...", flush=True)

try:
    print("Importing tkinter...", flush=True)
    from tkinter import messagebox
    from tkinter import *
    from tkinter import simpledialog
    import tkinter
    from tkinter import filedialog
    from tkinter.filedialog import askopenfilename
    print("✓ tkinter imported", flush=True)
    
    print("Importing numpy...", flush=True)
    import numpy as np
    print("✓ numpy imported", flush=True)
    
    print("Importing matplotlib...", flush=True)
    import matplotlib.pyplot as plt
    print("✓ matplotlib imported", flush=True)
    
    print("Importing cv2...", flush=True)
    import cv2
    print("✓ cv2 imported", flush=True)
    
    print("\nAll imports successful! Now running Main.py...\n", flush=True)
    
    # Run actual Main.py
    with open('Main.py') as f:
        exec(f.read())
        
except Exception as e:
    print(f"\nERROR: {type(e).__name__}: {e}", flush=True)
    traceback.print_exc()
    sys.exit(1)
