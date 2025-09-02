import cv2 
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time
import os


vido_cap = cv2.VideoCapture(0)


detector = HandDetector(staticMode=False, maxHands=2, modelComplexity=1, detectionCon=0.5, minTrackCon=0.5)


folder = r"Data\Z"  
os.makedirs(folder, exist_ok=True) 

counter = 0  


imgSizes = 300
offset = 20

while True:
    success, img = vido_cap.read()  
    hands, img = detector.findHands(img, draw=True, flipType=True)  

    if hands:
       
        hand1 = hands[0]
        lmList1 = hand1["lmList"]
        bbox1 = hand1["bbox"]
        center1 = hand1['center']
        handType1 = hand1["type"]

    
        x, y, w, h = bbox1

       
        imgWhite = np.ones((imgSizes, imgSizes, 3), np.uint8) * 255

        
        imgCrop = img[y-offset:y+h+offset, x-offset:x+w+offset]

       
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

        
        cv2.imshow("imgWhite_BG", imgWhite)

        
        fingers1 = detector.fingersUp(hand1)
        print(f'H1 = {fingers1.count(1)}', end=" ")

     
        length, info, img = detector.findDistance(
            lmList1[8][0:2], lmList1[12][0:2], img, color=(255, 0, 255), scale=10
        )

   
    cv2.imshow("Image", img)

    
    key = cv2.waitKey(1)

   
    if key == ord('s'):
        counter += 1
        cv2.imwrite(f'{folder}/Image_{time.time()}.jpg', imgWhite)
        print(f"Saved Image {counter}")
