import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math
import time
import tkinter as tk
from tkinter import Label, Radiobutton, StringVar
from PIL import Image, ImageTk
import pyttsx3  

np.set_printoptions(suppress=True)
vido_cap = cv2.VideoCapture(0)
detector = HandDetector(staticMode=False, maxHands=2, modelComplexity=1, detectionCon=0.5, minTrackCon=0.5)
classifier = Classifier("lk/keras_model.h5", "lk/labels.txt")
labels = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
          "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]

detected_word = ""
last_detected = ""
cooldown_time = 1.5
last_time = time.time()
letter_buffer = []
buffer_size = 10
imgSizes = 300
offset = 20


tts_engine = pyttsx3.init()


def set_voice(voice_type):
    voices = tts_engine.getProperty('voices')
    if voice_type == "Male":
        tts_engine.setProperty('voice', voices[0].id)  
    elif voice_type == "Female":
        tts_engine.setProperty('voice', voices[1].id)  

def speak_text(text):
    tts_engine.say(text)
    tts_engine.runAndWait()


root = tk.Tk()
root.title("Sign Language to Text Conversion")
root.geometry("900x700")
root.configure(bg="#f4f4f9")


label_detected_letter = Label(root, text="Detected Letter: ", font=("Helvetica", 16), bg="#f4f4f9", fg="#333")
label_detected_letter.pack(pady=10)

label_detected_word = Label(root, text="Detected Word: ", font=("Helvetica", 16), bg="#f4f4f9", fg="#333")
label_detected_word.pack(pady=10)


canvas = tk.Canvas(root, width=640, height=480, bg="#000")
canvas.pack(pady=20)


voice_var = StringVar(value="Male") 
frame_voice = tk.Frame(root, bg="#f4f4f9")
frame_voice.pack(pady=10)

label_voice = Label(frame_voice, text="Select Voice:", font=("Helvetica", 14), bg="#f4f4f9", fg="#333")
label_voice.grid(row=0, column=0, padx=10)

radio_male = Radiobutton(frame_voice, text="Male", variable=voice_var, value="Male", font=("Helvetica", 12), bg="#f4f4f9", command=lambda: set_voice("Male"))
radio_male.grid(row=0, column=1, padx=10)

radio_female = Radiobutton(frame_voice, text="Female", variable=voice_var, value="Female", font=("Helvetica", 12), bg="#f4f4f9", command=lambda: set_voice("Female"))
radio_female.grid(row=0, column=2, padx=10)

def update_frame():
    global detected_word, last_detected, last_time, letter_buffer

    success, img = vido_cap.read()
    if not success:
        return

    hands, img = detector.findHands(img, draw=True, flipType=True)
    imgOutput = img.copy()

    if hands:
        hand1 = hands[0]
        x, y, w, h = hand1['bbox']
        imgWhite = np.ones((imgSizes, imgSizes, 3), np.uint8) * 255

        imgHeight, imgWidth = img.shape[:2]
        x1 = max(0, x - offset)
        y1 = max(0, y - offset)
        x2 = min(imgWidth, x + w + offset)
        y2 = min(imgHeight, y + h + offset)
        imgCrop = img[y1:y2, x1:x2]

        aspectRatio = h / w

        if aspectRatio > 1:
            k = imgSizes / h
            wCal = math.ceil(k * w)
            imgResize = cv2.resize(imgCrop, (wCal, imgSizes))
            wGap = math.ceil((imgSizes - wCal) / 2)
            imgWhite[:, int(wGap):int(wGap) + imgResize.shape[1]] = imgResize
        else:
            k = imgSizes / w
            hCal = math.ceil(k * h)
            imgResize = cv2.resize(imgCrop, (imgSizes, hCal))
            hGap = math.ceil((imgSizes - hCal) / 2)
            imgWhite[int(hGap):int(hGap) + imgResize.shape[0], :] = imgResize

        predictions, index = classifier.getPrediction(imgWhite)
        detected_letter = labels[index]

        letter_buffer.append(detected_letter)
        if len(letter_buffer) > buffer_size:
            letter_buffer.pop(0)

        if len(set(letter_buffer)) == 1 and detected_letter != last_detected and time.time() - last_time > cooldown_time:
            detected_word += detected_letter
            last_detected = detected_letter
            last_time = time.time()

           
            speak_text(detected_word)

        
        label_detected_letter.config(text=f"Detected Letter: {detected_letter}")
        label_detected_word.config(text=f"Detected Word: {detected_word}")

    imgRGB = cv2.cvtColor(imgOutput, cv2.COLOR_BGR2RGB)
    imgPIL = Image.fromarray(imgRGB)
    imgTk = ImageTk.PhotoImage(image=imgPIL)

    canvas.create_image(0, 0, anchor=tk.NW, image=imgTk)
    canvas.imgTk = imgTk

    root.after(10, update_frame)


set_voice("Male")

update_frame()


root.mainloop()
