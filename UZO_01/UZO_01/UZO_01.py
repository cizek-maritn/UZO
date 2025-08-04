import cv2
import numpy as np
import matplotlib.pyplot as plt

def load_images():
    histlist=[]
    for i in range(9):
        fn="im0"+str(i+1)+".jpg"
        bgr=cv2.imread(fn)
        gs=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hist=cv2.calcHist([gs], [0], None, [256], [0,256])
        histlist.append(hist)
    #print(str(histlist[2]))
    return histlist

def hist_distance(h,n):
    currenthist=h[n]
    distdict={}
    for i in range(9):
        calchist=h[i]
        dist=0
        for j in range(256):
            dist+=np.sqrt(np.power((currenthist[j]-calchist[j]),2))
        distdict.update({i+1:dist[0]})
    d=dict(sorted(distdict.items(), key=lambda item: item[1]))
    x=list(d.keys())
    return x
    #print(str(x))

def show(h):
    plt.figure("distances")
    for i in range(9):
        x=hist_distance(h,i)
        for j in range(9):
            plt.subplot(9,9,((9*(i))+j)+1)
            print(str(((9*(i))+j)+1))
            bgr=cv2.imread("im0"+str(x[j])+".jpg")
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            plt.imshow(rgb)
    plt.show()

if __name__ == '__main__':
    h=load_images()
    show(h)

