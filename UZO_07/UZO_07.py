import numpy as np
import matplotlib.pyplot as plt
import cv2
from itertools import groupby

#funkce pro nacteni obrazku
def load_image(fn):
    bgr = cv2.imread(fn)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

#funkce pro sedoton podle zelenho kanalu
def green_gs(img):

    #bez pretypovani na np.float32 mi to cv2.calcHist odmital vzit
    mat=np.zeros(img.shape[:2], dtype=np.float32)

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):

            #stejny problem jako vyse
            r=np.float32(img[i][j][0])
            g=np.float32(img[i][j][1])
            b=np.float32(img[i][j][2])
            mat[i][j]=(g*255)/(r+g+b)
    return mat

#funkce pro ziskani histogramu
def get_hist(img, ch):
    histogram=cv2.calcHist([img], ch, None, [256], [0,256])
    return histogram

#prahovani sedotonnoveho obrazu, prah jsem urcil ucne
def threshold(img, prah):
    #for i in range(img.shape[0]):
    #    for j in range(img.shape[1]):
    #        if img[i][j]>=prah:
    #            img[i][j]=255
    #        else:
    #            img[i][j]=0

    # nasel jsem tuto funkci az potom co jsem napsal to zakomentovane
    ret,thresh = cv2.threshold(img,prah,255,0)
    return thresh

#https://learnopencv.com/find-center-of-blob-centroid-using-opencv-cpp-python/
#upraveno pro tento program
def centers(thresh):
    temp=np.uint8(thresh)
    contours, hierarchy = cv2.findContours(temp,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    results=[]

    for c in range(1,len(contours)):
        # calculate moments for each contour
        M = cv2.moments(contours[c])
 
        # calculate x,y coordinate of center
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
        results.append(cX)
        results.append(cY)

        #rovnou kreslim teziste
        cv2.circle(img, (cX,cY), 5, (255, 255, 255), -1)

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
            if current==0:
                #pripad sameho pozadi
                if top==left==topleft==topright==255:
                    current=counter
                    counter+=1

                else:
                    #zasahy objektu
                    #pokud se bude vyskytovat jen jedna hodnota a pripadne nuly, vezme to nenulovou hodnotu (pripad 2.)
                    #pokud budeme mit vice hodnot (napr. 2 a 7), vzdy vezmeme tu mensi
                    if left!=255:
                        minim=min(left,minim)
                        vals.append(left)

                    if topleft!=255:
                        minim=min(topleft,minim)
                        vals.append(topleft)

                    if top!=255:
                        minim=min(top,minim)
                        vals.append(top)

                    if topright!=255:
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
            if colors[i][j]<255:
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

if __name__ == "__main__":

    #volani funkci
    img=load_image("cv07_segmentace.bmp")
    hist=get_hist(img, [1])
    ggs=green_gs(img)
    ggs_hist=get_hist(ggs, [0])

    #prvni vykresleni
    plt.subplot(2,2,1)
    plt.imshow(img)
    plt.title("puvodni obrazek")
    plt.subplot(2,2,2)
    plt.plot(hist)
    plt.title("histogram puvodniho obrazku")
    plt.subplot(2,2,3)
    plt.imshow(ggs, cmap="gray")
    plt.title("grayscale podle zeleneho kanalu")
    plt.subplot(2,2,4)
    plt.plot(ggs_hist)
    plt.title("histogram grayscalu")
    plt.show()

    #druhe volani funkci
    ggs=threshold(ggs, 106)

    #kvuli jednomu bodu nebudu implementovavat erozi a dilataci
    #snizeni prahu se bodu zbavi, ale vytvori diry
    ggs[35][6]=255

    colors, vals=coloring(ggs)

    #druhe vykreslovani
    plt.subplot(1,2,1)
    plt.imshow(ggs, cmap="gray")
    plt.title("prahovany obraz")
    plt.subplot(1,2,2)
    plt.imshow(colors, cmap="gray")
    plt.title("zabarveny obraz")
    plt.show()

    #treti volani

    #teziste, potrebuje binarni obraz
    points=centers(ggs)

    total=0
    c=0
    # spocitani hodnot, vypis informaci
    for i in vals.values():

        #teziste jsou od zdola, hodnoty od shora
        list_index=len(points)-(2*(c+1))
        c+=1

        #hodnota mince
        if i > 4000:
            coin=5
        else:
            coin=1

        total+=coin

        print("Na souradnicich: " + str(points[list_index]) + " " + str(points[list_index+1]) + " se nachazi: " + str(coin))

    print("Celkova hodnota minci je: " + str(total))
    cv2.imshow("Image",img)
    cv2.waitKey(0)