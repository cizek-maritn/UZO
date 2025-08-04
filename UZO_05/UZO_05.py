from audioop import avgpp
import numpy as np
import matplotlib.pyplot as plt
import cv2

def load_image(fn):
    bgr = cv2.imread(fn)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return rgb

def get_dft(gs):
    #gs = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    fft2 = np.fft.fft2(gs)

    spectrum = np.abs(fft2)
    shifted_spectrum=np.fft.fftshift(spectrum)

    return shifted_spectrum

def avg_filter(img):
    kernel=np.ones((3,3),np.float32)/9
    dst=cv2.filter2D(img,-1,kernel)
    return dst

def crop(image, x, y, size):
    top = max(y - size // 2, 0)
    #print(str(top))
    bottom = min(y + size // 2 + 1, image.shape[0])
    #print(str(bottom))
    left = max(x - size // 2, 0)
    #print(str(left))
    right = min(x + size // 2 + 1, image.shape[1])
    #print(str(right))

    return image[top:bottom, left:right]

def rot_mask(img):
    size=3
    dst=np.zeros(img.shape)

    for y in range(0, img.shape[0]):
        for x in range(0, img.shape[1]):
            mask_1 = crop(img, x - 1, y - 1, size)
            mask_2 = crop(img, x - 1, y + 0, size)
            mask_3 = crop(img, x - 1, y + 1, size)
            mask_4 = crop(img, x,     y - 1, size)
            mask_5 = crop(img, x,     y + 1, size)
            mask_6 = crop(img, x + 1, y - 1, size)
            mask_7 = crop(img, x + 1, y + 0, size)
            mask_8 = crop(img, x + 1, y + 1, size)

            masks = [mask_1, mask_2, mask_3, mask_4, mask_5, mask_6, mask_7, mask_8]
            lowest_variance_index = np.argmin([np.var(x) for x in masks])

            dst[y, x] = np.mean(masks[lowest_variance_index])

    return dst

def median_filter(img):
    dst=cv2.medianBlur(img, 3)
    return dst

def plot(img):
    avg=avg_filter(img)
    rot=rot_mask(img)
    med=median_filter(img)
    imgs=[img, avg, rot, med]
    #hists=[get_hist(x) for x in imgs]
    spectrums=[get_dft(x) for x in imgs]
    for i in range(4):
        plt.subplot(2,4,i+1)
        plt.imshow(imgs[i], cmap="gray")
        #plt.subplot(4,3, (i*row)+2)
        #plt.plot(hists[i])
        plt.subplot(2,4, i+5)
        plt.imshow(np.log(spectrums[i]), cmap="jet")
    plt.show()


if __name__ == "__main__":
    img1=load_image("cv05_robotS.bmp")
    img2=load_image("cv05_PSS.bmp")
    plot(img1)
    plot(img2)
    
    #plt.imshow(np.log(shifted_spectrum), cmap='jet')
    #plt.colorbar()
