import numpy as np
import matplotlib.pyplot as plt
import cv2

#https://uivty.cs.cas.cz/~horcik/Teaching/applications/node3.html

def load_img(fn):
    bgr = cv2.imread(fn)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

def rotate(img, deg):
    h, w = img.shape[:2]
    center = np.array([w // 2, h // 2])

    rad = np.deg2rad(deg % 360)
    cos = np.cos(rad)
    sin = np.sin(rad)

    rot_mat = ([[cos, -sin],[sin, cos]])
    inv_rot_mat = np.linalg.inv(rot_mat)

    size = np.array([[w, h]] * 2)
    rot_size = np.abs(rot_mat * size).sum(axis=0)
    rot_center = rot_size // 2

    rot_img = np.zeros((int(rot_size[1]), int(rot_size[0]), 3), dtype=np.uint8)

    for i in range(int(rot_size[1])):
        for j in range(int(rot_size[0])):
            coords = np.dot(inv_rot_mat, np.array([i-rot_center[1], j-rot_center[0]]))
            rot_coords = coords + center

            if 0 <= rot_coords[0] < w and 0 <= rot_coords[1] < h:
                rot_img[i,j,:]=img[int(rot_coords[0]), int(rot_coords[1]), :]

    return rot_img

if __name__ == "__main__":
    data = load_img("cv03_robot.bmp")
    rot_data = rotate(data, 273)
    plt.subplot(1,2,1)
    plt.imshow(data)
    plt.subplot(1,2,2)
    plt.imshow(rot_data)
    plt.show()
