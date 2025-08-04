import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

def init():
    image = cv2.imread("cv02_vzor_hrnecek.bmp")
    cap = cv2.VideoCapture('cv02_hrnecek.mp4')
    firstframe_check = True

    #rozmer vzoru
    y1, x1, _ = np.floor_divide(image.shape, 2)
    y2, x2, _ = np.floor_divide(image.shape, 2)

    #prevedeni vzoru na hsv
    imagehsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    #histogram
    imagehist, _ = np.histogram(imagehsv[:,:,0], 180, (0, 180))
    maximum=np.max(imagehist[0])
    imagehist = imagehist/maximum
    #print(str(maximum))
    #print(str(newimghist))
    #print(str(imghist[0][5]))

    while True:
        ret, bgr = cap.read()
        if not ret:
            break

        if firstframe_check:
            firstframe_check=False
            xt,yt = first_frame(bgr, imagehist)
        else:
            xt,yt = next_frame(bgr, imagehist, coords)

        xt1 = abs(int(xt-x1))
        yt1 = abs(int(yt-y1))
        xt2 = abs(int(xt+x2))
        yt2 = abs(int(yt+y2))
        coords = (xt1, yt1, xt2, yt2)

        print("teziste: "+str(xt)+" "+str(yt))
        cv2.rectangle(bgr, (xt1, yt1), (xt2, yt2), (0, 255, 0), 2)

        cv2.imshow('Image', bgr)

        key = 0xFF & cv2.waitKey(30)
        if key == 27:
            break
    
    cv2.destroyAllWindows()

def coord_calc(projection):
    x, y = np.meshgrid(np.arange(projection.shape[1]), np.arange(projection.shape[0]))

    xt = np.sum(x * projection) / np.sum(projection)
    yt = np.sum(y * projection) / np.sum(projection)

    return xt, yt

def first_frame(bgr, hist):
    hsv=cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    projection=hist[hsv[:,:,0]]
    xt,yt = coord_calc(projection)
    return xt,yt

def next_frame(bgr, hist, coords):
    hsv=cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    projection=hist[hsv[:,:,0]]
    projection=projection[coords[1]:coords[3], coords[0]:coords[2]]
    xt,yt = coord_calc(projection)

    xt=int(coords[0]+xt)
    yt=int(coords[1]+yt)

    return xt,yt

if __name__ == "__main__":
    init()