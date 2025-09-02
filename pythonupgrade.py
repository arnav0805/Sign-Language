import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math
import time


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

while True:
    success, img = vido_cap.read()
    if not success:
        break

    hands, img = detector.findHands(img, draw=True, flipType=True)
    imgOutput = img.copy()

   
    cv2.putText(imgOutput, f"Word: {detected_word}", (50, 400),
                cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 0), 2)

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

        
        cv2.putText(imgOutput, detected_letter, (x + 45, y - 20),
                    cv2.FONT_HERSHEY_COMPLEX, 2, (255, 0, 255), 2)

  
    cv2.imshow("Image", imgOutput)
    cv2.waitKey(1)
