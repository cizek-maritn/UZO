import numpy as np
import matplotlib.pyplot as plt
import cv2
from itertools import groupby
from collections import deque

#funkce pro nacteni obrazku
def load_image(fn):
    bgr = cv2.imread(fn)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

def get_hist(img, ch):
    histogram=cv2.calcHist([img], ch, None, [256], [0,256])
    return histogram

def threshold(img, prah):
    thresh=np.copy(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            if img[i][j]>=prah:
                thresh[i][j]=1
            else:
                thresh[i][j]=0

    # nasel jsem tuto funkci az potom co jsem napsal to zakomentovane
    #ret,thresh = cv2.threshold(img,prah,255,0)
    return thresh

def centers(thresh):
    points = []

    for i in range(1, np.max(thresh) + 1):
        copy = np.zeros_like(thresh)
        copy[thresh == i] = 1

        # Pokud není "celé zrno", tak nepoèítáme
        if np.sum(copy) < 90:
            continue

        moments = cv2.moments(copy, True)
        cX=int(moments["m10"] / moments["m00"])
        cY=int(moments["m01"] / moments["m00"])
        points.append([int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])])
        cv2.circle(img, (cX,cY), 5, (0, 255, 0), -1)

    return points

#barveni oblasti
def coloring(image):
    rows, cols = image.shape
    visited = np.zeros_like(image).astype("bool")
    colors = np.zeros_like(image).astype("uint8")

    directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

    def is_valid(x, y):
        return 0 <= x < rows and 0 <= y < cols

    def bfs(x, y, color):
        queue = deque([(x, y)])
        visited[x][y] = True
        colors[x][y] = color

        # Zkoumáme všechny okolní body, dokud je v rámci obrázku, nebyli jsme na nìm a je vysegmentovaný jako 1
        while queue:
            current_x, current_y = queue.popleft()

            for dx, dy in directions:
                new_x, new_y = current_x + dx, current_y + dy
                if is_valid(new_x, new_y) and not visited[new_x][new_y] and image[new_x][new_y] == 1:
                    queue.append((new_x, new_y))
                    visited[new_x][new_y] = True
                    colors[new_x][new_y] = color

    color_count = 0
    for i in range(rows):
        for j in range(cols):
            if not visited[i][j] and image[i][j] == 1:
                color_count += 1
                bfs(i, j, color_count)

    return colors


#https://stackoverflow.com/questions/3844801/check-if-all-elements-in-a-list-are-identical
#kontrola, zda jsou list itemy stejne
def all_equal(iterable):
    g = groupby(iterable)
    return next(g, True) and not next(g, False)

if __name__ == "__main__":
    img=load_image("cv09_rice.bmp")
    gs=cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    hist=get_hist(gs, [0])
    thresh=threshold(gs, 130)

    colors=coloring(thresh)

    points=centers(colors)

    print(str(len(points)))

    plt.subplot(2,2,1)
    plt.plot(hist)
    plt.subplot(2,2,2)
    plt.imshow(thresh, cmap="gray")
    plt.subplot(2,2,3)
    plt.imshow(colors, cmap="gray")
    plt.subplot(2,2,4)
    plt.imshow(img)
    plt.show()

    img=load_image("cv09_rice.bmp")
    gs=cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    tophat_img = cv2.morphologyEx(gs, cv2.MORPH_TOPHAT, np.ones((3,3), np.uint8), iterations=15)

    thresh=threshold(tophat_img, 70)

    hist=get_hist(tophat_img, [0])

    colors=coloring(thresh)

    points=centers(colors)

    print(str(len(points)))

    plt.subplot(2,2,1)
    plt.plot(hist)
    plt.subplot(2,2,2)
    plt.imshow(thresh, cmap="gray")
    plt.subplot(2,2,3)
    plt.imshow(colors, cmap="gray")
    plt.subplot(2,2,4)
    plt.imshow(img)
    plt.show()