import numpy as np
import matplotlib.pyplot as plt
import cv2
from itertools import groupby

def load_image(fn):
    bgr = cv2.imread(fn)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

def get_hist(img, ch):
    histogram=cv2.calcHist([img], ch, None, [256], [0,256])
    return histogram

def threshold(img, prah, invert):
    ret,thresh = cv2.threshold(img,prah,255,invert)
    return thresh

def centers(thresh):
    temp=np.uint8(thresh)
    contours, hierarchy = cv2.findContours(temp,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    results=[]

    for c in range(0,len(contours)):
        # calculate moments for each contour
        M = cv2.moments(contours[c])
 
        # calculate x,y coordinate of center
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
        results.append(cX)
        results.append(cY)

        #rovnou kreslim teziste
        cv2.circle(img, (cX,cY), 5, (0, 255, 0), -1)

    return results

#barveni oblasti
def coloring(img):
    counter=1
    colors=np.copy(img)

    #minimalni hodnota v prohledavanem okoli, predpokladam ze nebude extremne vysoka
    minim=300

    #tabulka
    tab={}

    #temp list
    vals=[]

    #vynechavam okraje
    for i in range(1,img.shape[0]):
        for j in range(1, img.shape[1]-1):

            #nechci furt volat img[indexy]
            current = colors[i][j]
            left = colors[i][j-1]
            topleft = colors[i-1][j-1]
            top = colors[i-1][j]
            topright = colors[i-1][j+1]

            #pokud nalezneme objekt
            if current==255:
                #pripad sameho pozadi
                if top==left==topleft==topright==0:
                    current=counter
                    counter+=1

                else:
                    #zasahy objektu
                    #pokud se bude vyskytovat jen jedna hodnota a pripadne nuly, vezme to nenulovou hodnotu (pripad 2.)
                    #pokud budeme mit vice hodnot (napr. 2 a 7), vzdy vezmeme tu mensi
                    if left!=0:
                        minim=min(left,minim)
                        vals.append(left)

                    if topleft!=0:
                        minim=min(topleft,minim)
                        vals.append(topleft)

                    if top!=0:
                        minim=min(top,minim)
                        vals.append(top)

                    if topright!=0:
                        minim=min(topright,minim)
                        vals.append(topright)

                    #prirazeni hodnoty
                    current=minim

                    #3. pripad (vice hodnot)
                    if not all_equal(vals):
                        for k in range(len(vals)):
                            if vals[k]>minim:

                                #naraz muzou byt v hledanem okoli pouze dve ruzne nenulove hodnoty
                                maxim=vals[k]

                                #pridam do tabulky opacne, ruzne klice muzou mit stejnou hodnotu
                                #muzu teda udelat 7->2 a zaroven 11->2
                                if minim in tab:
                                    tab.update({maxim: tab.get(minim)})
                                else:
                                    tab.update({maxim: minim})
                                break

                    #reset hodnot
                    minim=300
                    vals=[]

                #ulozim hodnotu
                colors[i][j]=current

    #rovnou spocitam pocet bodu kazdeho objektu
    coin_dict={}

    #druhy pruchod obrazem, "srovnam" barvy
    for i in range(1,colors.shape[0]):
        for j in range(1, colors.shape[1]):

            #pokud bod neni pozadi
            if colors[i][j]!=0:
                #pokud hodnota odkazuje na jinou v tabulce
                if colors[i][j] in tab:
                    #zmen barvu
                    colors[i][j]=tab.get(colors[i][j])

                #pocitani bodu
                if colors[i][j] in coin_dict:
                    coin_dict[colors[i][j]]=coin_dict.get(colors[i][j])+1
                else:
                    coin_dict.update({colors[i][j]: 1})

    return colors, coin_dict

#https://stackoverflow.com/questions/3844801/check-if-all-elements-in-a-list-are-identical
#kontrola, zda jsou list itemy stejne
def all_equal(iterable):
    g = groupby(iterable)
    return next(g, True) and not next(g, False)

def erode(gs, k):
    return cv2.erode(gs, k)

def dilate(gs, k):
    return cv2.dilate(gs, k)

if __name__ == "__main__":
    #image 1
    orig_img=load_image("cv08_im1.bmp")
    img=np.copy(orig_img)
    gs=cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    thresh=threshold(gs, 95, 1)
    kernel=np.ones((6,6),np.uint8)

    processed=np.copy(thresh)
    processed=cv2.erode(processed, kernel)
    processed=cv2.dilate(processed, kernel)

    #colors, vals = coloring(processed)
    points=centers(processed)

    plt.subplot(2,2,1)
    plt.imshow(orig_img)
    plt.subplot(2,2,2)
    plt.imshow(thresh, cmap="gray")
    plt.subplot(2,2,3)
    plt.imshow(processed, cmap="gray")
    plt.subplot(2,2,4)
    plt.imshow(img)
    plt.show()

    #image 2
    orig_img=load_image("cv08_im2.bmp")
    img=cv2.cvtColor(orig_img, cv2.COLOR_RGB2HSV)
    hue=img[:,:,0]
    thresh=threshold(hue, 111, 0)

    kernel=np.ones((7,7),np.uint8)
    processed=np.copy(thresh)
    processed=cv2.erode(processed, kernel)
    processed=cv2.dilate(processed, kernel)

    plt.subplot(2,2,1)
    plt.imshow(orig_img)
    plt.subplot(2,2,2)
    plt.imshow(processed, cmap="gray")
    plt.subplot(2,2,3)
    plt.imshow(hue, cmap="jet")

    points=centers(processed)

    plt.subplot(2,2,4)
    plt.imshow(img)
    plt.show()