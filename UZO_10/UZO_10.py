import numpy as np
import matplotlib.pyplot as plt
import cv2
from itertools import groupby

#funkce pro nacteni obrazku
def load_image(fn):
    bgr = cv2.imread(fn)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

def get_hist(img, ch):
    histogram=cv2.calcHist([img], ch, None, [256], [0,256])
    return histogram

def threshold(img, prah):
    #thresh=np.copy(img)
    #for i in range(img.shape[0]):
    #    for j in range(img.shape[1]):
    #        if img[i][j]>=prah:
    #            thresh[i][j]=1
    #        else:
    #            thresh[i][j]=0

    # nasel jsem tuto funkci az potom co jsem napsal to zakomentovane
    ret,thresh = cv2.threshold(img,prah,255,1)
    return thresh

#z UZO_09
def centers(thresh):
    points = []

    for i in range(2, np.max(thresh) + 1):
        copy = np.zeros_like(thresh)
        copy[thresh == i] = 1

       
        if np.sum(copy) < 90:
            continue

        moments = cv2.moments(copy, True)
        cX=int(moments["m10"] / moments["m00"])
        cY=int(moments["m01"] / moments["m00"])
        points.append([int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])])
        cv2.circle(img, (cX,cY), 5, (0, 255, 0), -1)

    return points

if __name__ == "__main__":
    #stejny proces jako z UZO_08
    img = load_image("cv10_mince.jpg")
    gs = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    hist = get_hist(gs, [0])
    thresh = threshold(gs, 135)
    kernel=np.ones((6,6),np.uint8)

    processed=np.copy(thresh)
    processed=cv2.dilate(processed, kernel)
    processed=cv2.erode(processed, kernel)

    #watershed dle https://docs.opencv.org/4.x/d3/db4/tutorial_py_watershed.html
    dist_transform = cv2.distanceTransform(processed,cv2.DIST_L2,5)
    ret, sure_fg = cv2.threshold(dist_transform,0.7*dist_transform.max(),255,0)

    sure_fg=np.uint8(sure_fg)
    processed=np.uint8(processed)
    unknown=cv2.subtract(processed*255,sure_fg)

    ret, markers = cv2.connectedComponents(sure_fg)
    markers=markers+1
    markers[unknown==1]=0

    img_proc=np.copy(img)
    watershed=cv2.watershed(img_proc, markers)
    img_proc[markers == -1] = [255,0,0]

    #vykresleni stredu
    points=centers(markers[1:])

    plt.subplot(2,2,1)
    plt.imshow(img)
    plt.subplot(2,2,2)
    plt.imshow(img_proc, cmap="jet")
    plt.subplot(2,2,3)
    plt.imshow(processed, cmap="gray")
    plt.subplot(2,2,4)
    plt.imshow(markers, cmap="jet")
    plt.show()
