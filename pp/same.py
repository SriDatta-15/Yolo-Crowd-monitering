from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
import numpy as np 
import matplotlib.pyplot as plt
import cv2

global filename, model
labels = ['Person', 'Crowd']
CONFIDENCE_THRESHOLD = 0.3
GREEN = (113, 204, 46)
RED = (71, 99, 255)
YELLOW = (66, 203, 245)
VIDEO_PROCESS_EVERY_N_FRAMES = 2
VIDEO_RESIZE = (640, 480)
global count
model = None
YOLO_CLASS = None
_CLASS_CACHE = {
    'person_ids': [],
    'weapon_ids': [],
    'names': {},
}

WEAPON_KEYWORDS = {
    'weapon', 'gun', 'pistol', 'revolver', 'rifle', 'shotgun',
    'knife', 'dagger', 'machete', 'sword'
}

main = tkinter.Tk()
main.title("YoloV8 powered AI based real time CCTV survellance system for intelligent crowd monitering & Detection") #designing main screen
main.geometry("1300x1200")

 
#fucntion to load YoloV8 model
def loadModel():
    global filename, model, YOLO_CLASS
    text.delete('1.0', END)
    try:
        if model is not None:
            text.insert(END, "YoloV8 Model already loaded")
            return
        if YOLO_CLASS is None:
            from ultralytics import YOLO
            YOLO_CLASS = YOLO
        model = YOLO_CLASS('yolov8n.pt')
        _update_class_cache()
        #model = YOLO("yolov8_model/best.pt")
        text.insert(END,"YoloV8 Model Loaded")
    except Exception as e:
        model = None
        messagebox.showerror("Error", f"Unable to load YOLOv8 model.\n\n{e}\n\nInstall or upgrade TensorBoard to at least 1.15.0, then reinstall requirements.")


def get_model_names():
    names = getattr(model, 'names', {})
    if isinstance(names, list):
        return {idx: name for idx, name in enumerate(names)}
    return names if isinstance(names, dict) else {}


def _update_class_cache():
    names = get_model_names()
    person_ids = []
    weapon_ids = []

    for cls_id, cls_name in names.items():
        name = str(cls_name).strip().lower()
        if name == 'person':
            person_ids.append(int(cls_id))
        if any(keyword in name for keyword in WEAPON_KEYWORDS):
            weapon_ids.append(int(cls_id))

    _CLASS_CACHE['person_ids'] = person_ids
    _CLASS_CACHE['weapon_ids'] = weapon_ids
    _CLASS_CACHE['names'] = names


def get_target_class_ids():
    if not _CLASS_CACHE['names']:
        _update_class_cache()
    return _CLASS_CACHE['person_ids'], _CLASS_CACHE['weapon_ids'], _CLASS_CACHE['names']


def box_overlap_or_near(person_box, weapon_box, margin=40):
    px1, py1, px2, py2 = person_box
    wx1, wy1, wx2, wy2 = weapon_box

    return not (
        wx2 < (px1 - margin) or
        wx1 > (px2 + margin) or
        wy2 < (py1 - margin) or
        wy1 > (py2 + margin)
    )


def run_detection(frame):
    detections = model.predict(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]
    person_ids, weapon_ids, names = get_target_class_ids()

    person_boxes = []
    weapon_boxes = []

    boxes = detections.boxes.data
    if hasattr(boxes, 'cpu'):
        boxes = boxes.cpu().numpy()

    for data in boxes:
        confidence = float(data[4])
        cls_id = int(data[5])

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        xmin, ymin, xmax, ymax = int(data[0]), int(data[1]), int(data[2]), int(data[3])

        if cls_id in person_ids:
            person_boxes.append((xmin, ymin, xmax, ymax, confidence, cls_id))
        elif cls_id in weapon_ids:
            weapon_boxes.append((xmin, ymin, xmax, ymax, confidence, cls_id))

    for i, (xmin, ymin, xmax, ymax, confidence, _) in enumerate(person_boxes, start=1):
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), GREEN, 2)
        cv2.putText(
            frame,
            f"Person {i} {confidence:.2f}",
            (xmin, max(20, ymin - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            GREEN,
            2,
        )

    weapon_near_person_count = 0
    for j, (xmin, ymin, xmax, ymax, confidence, cls_id) in enumerate(weapon_boxes, start=1):
        weapon_name = str(names.get(cls_id, 'weapon'))
        near_person = any(
            box_overlap_or_near((px1, py1, px2, py2), (xmin, ymin, xmax, ymax))
            for px1, py1, px2, py2, _, _ in person_boxes
        )
        color = YELLOW if near_person else RED
        if near_person:
            weapon_near_person_count += 1

        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
        cv2.putText(
            frame,
            f"{weapon_name} {j} {confidence:.2f}",
            (xmin, max(20, ymin - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    return frame, len(person_boxes), len(weapon_boxes), weapon_near_person_count, names
    
def imageDetection():
    global model, count
    if model is None:
        messagebox.showerror("Error", "Load the YOLOv8 model first.")
        return
    text.delete('1.0', END)
    filename = filedialog.askopenfilename(initialdir="images") #upload dataset file
    if not filename:
        return
    text.insert(END,filename+" loaded\n\n")
    frame = cv2.imread(filename)
    if frame is None:
        messagebox.showerror("Error", "Could not load selected image.")
        return
    frame = cv2.resize(frame, (700, 600))
    frame, person_count, weapon_count, weapon_near_person_count, names = run_detection(frame)

    _, weapon_ids, _ = get_target_class_ids()
    if not weapon_ids:
        text.insert(
            END,
            "Warning: No weapon class found in this model. "
            "Use a custom trained model with weapon labels for better results.\n\n"
        )

    text.insert(END, f"Persons detected: {person_count}\n")
    text.insert(END, f"Weapons detected: {weapon_count}\n")
    text.insert(END, f"Weapons near person: {weapon_near_person_count}\n")
    cv2.imshow("Drone Object Detection from Image", frame)
    cv2.waitKey(0)

def videoDetection():
    global model, count
    if model is None:
        messagebox.showerror("Error", "Load the YOLOv8 model first.")
        return
    text.delete('1.0', END)
    filename = filedialog.askopenfilename(initialdir="Video") #upload dataset file
    if not filename:
        return
    text.insert(END,filename+" loaded\n\n")
    video_cap = cv2.VideoCapture(filename)

    _, weapon_ids, names = get_target_class_ids()
    if not weapon_ids:
        text.insert(
            END,
            "Warning: No weapon class found in this model. "
            "Use a custom trained model with weapon labels for better results.\n\n"
        )

    frame_index = 0
    last_person_count = 0
    last_weapon_count = 0
    last_weapon_near_person_count = 0

    while True:
        ret, frame = video_cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, VIDEO_RESIZE)
        frame_index += 1

        if frame_index % VIDEO_PROCESS_EVERY_N_FRAMES == 0:
            frame, last_person_count, last_weapon_count, last_weapon_near_person_count, names = run_detection(frame)

        person_count = last_person_count
        weapon_count = last_weapon_count
        weapon_near_person_count = last_weapon_near_person_count

        cv2.putText(
            frame,
            f"Persons: {person_count}  Weapons: {weapon_count}  Near person: {weapon_near_person_count}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )
        cv2.imshow("Drone Object Detection from Video", frame)
        if cv2.waitKey(50) == ord("q"):
            break
    video_cap.release()
    cv2.destroyAllWindows()      
    
def close():
    main.destroy()

font = ('times', 16, 'bold')
title = Label(main, text='YoloV8 powered AI based real time CCTV survellance system for intelligent crowd monitering & Detection')
title.config(bg="#2B0B2B", fg='#F8FAFC')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 12, 'bold')
text=Text(main,height=20,width=150)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50,y=120)
text.config(font=font1)
text.config(bg='#F8FAFC', fg='#0F172A', insertbackground='#0F172A', highlightbackground='#CBD5E1', highlightcolor='#3B82F6', highlightthickness=1)


font1 = ('times', 13, 'bold')
loadButton = Button(main, text="Generate & Load YoloV8 Model", command=loadModel)
loadButton.place(x=50,y=550)
loadButton.config(font=font1, bg='#2563EB', fg='#FFFFFF', activebackground='#1D4ED8', activeforeground='#FFFFFF', relief='flat', padx=10, pady=6)  

imageButton = Button(main, text="Crowd Management from Images", command=imageDetection)
imageButton.place(x=330,y=550)
imageButton.config(font=font1, bg='#0EA5A4', fg='#FFFFFF', activebackground='#0F766E', activeforeground='#FFFFFF', relief='flat', padx=10, pady=6) 

videoButton = Button(main, text="Crowd Management from Videos", command=videoDetection)
videoButton.place(x=630,y=550)
videoButton.config(font=font1, bg='#7C3AED', fg='#FFFFFF', activebackground='#6D28D9', activeforeground='#FFFFFF', relief='flat', padx=10, pady=6)

exitButton = Button(main, text="Exit", command=close)
exitButton.place(x=950,y=550)
exitButton.config(font=font1, bg='#EF4444', fg='#FFFFFF', activebackground='#DC2626', activeforeground='#FFFFFF', relief='flat', padx=10, pady=6) 

main.config(bg='#E2E8F0')
main.mainloop()
