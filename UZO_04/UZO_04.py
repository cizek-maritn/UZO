import numpy as np
import matplotlib.pyplot as plt
import cv2

def load_image(fn):
    bgr = cv2.imread(fn)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

#stejny kod jako z MT
def correction(img, etal):
    width=img.shape[1]
    height=img.shape[0]
    new_img=np.zeros((height,width,3), dtype=int)
    for i in range(width):
        for j in range(height):
            red=img[j][i][0]
            green=img[j][i][1]
            blue=img[j][i][2]
            gray=etal[j][i][0]
            if (gray==0):
                gray=1
            new_red=(red/255)/(gray/255)
            new_green=(green/255)/(gray/255)
            new_blue=(blue/255)/(gray/255)
            new_img[j][i][0]=int(new_red*255)
            new_img[j][i][1]=int(new_green*255)
            new_img[j][i][2]=int(new_blue*255)
    return new_img

def get_hist(img):
    histogram=cv2.calcHist([img], [0], None, [256], [0,256])
    #print(str(histogram))
    return histogram

def hist_aprox(img, hist):
    width=img.shape[1]
    height=img.shape[0]
    new_img=img.copy()
    q0=0
    qk=255
    for x in range(width):
        for y in range(height):
            intensity=img[y,x,0]
            hist_inten=[int(x) for x in hist[0:intensity]]
            new_img[y,x]=((qk-q0)/(width*height))*sum(hist_inten)
    return new_img

def get_dft(img):
    gs = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    fft2 = np.fft.fft2(gs)

    spectrum = np.abs(fft2)
    shifted_spectrum=np.fft.fftshift(spectrum)

    return spectrum, shifted_spectrum

def filter_img(img):
    gs=cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)/255
    #print(str(gs))
    fft1 = np.fft.fftshift(np.fft.fft2(gs))

    #nacteni filtru
    dp0=cv2.imread("cv04c_filtDP.bmp", cv2.IMREAD_GRAYSCALE)/255
    dp1=cv2.imread("cv04c_filtDP1.bmp", cv2.IMREAD_GRAYSCALE)/255
    hp0=cv2.imread("cv04c_filtHP.bmp", cv2.IMREAD_GRAYSCALE)/255
    hp1=cv2.imread("cv04c_filtHP1.bmp", cv2.IMREAD_GRAYSCALE)/255

    #spektra
    dp0spec = fft1*dp0
    dp1spec = fft1*dp1
    hp0spec = fft1*hp0
    hp1spec = fft1*hp1

    #obrazky, invert fft
    dp0img = np.abs(np.fft.ifft2(np.fft.ifftshift(dp0spec)))
    dp1img = np.abs(np.fft.ifft2(np.fft.ifftshift(dp1spec)))
    hp0img = np.abs(np.fft.ifft2(np.fft.ifftshift(hp0spec)))
    hp1img = np.abs(np.fft.ifft2(np.fft.ifftshift(hp1spec)))

    #vykresleni dam sem protoze nechci dat return 8 hodnot
    plt.subplot(2,2,1)
    plt.imshow(np.log(np.abs(dp0spec)), cmap="jet")
    plt.subplot(2,2,2)
    plt.imshow(dp0img, cmap="gray")
    plt.subplot(2,2,3)
    plt.imshow(np.log(np.abs(dp1spec)), cmap="jet")
    plt.subplot(2,2,4)
    plt.imshow(dp1img, cmap="gray")
    plt.show()

    plt.subplot(2,2,1)
    plt.imshow(np.log(np.abs(hp0spec)), cmap="jet")
    plt.subplot(2,2,2)
    plt.imshow(hp0img, cmap="gray")
    plt.subplot(2,2,3)
    plt.imshow(np.log(np.abs(hp1spec)), cmap="jet")
    plt.subplot(2,2,4)
    plt.imshow(hp1img, cmap="gray")
    plt.show()

if __name__ == "__main__":

    #err1=load_image("cv04_f01.bmp")
    #etal1=load_image("cv04_e01.bmp")
    #fix1=correction(err1, etal1)
    #plt.figure("First")
    #plt.subplot(1,3,1)
    #plt.imshow(err1)
    #plt.subplot(1,3,2)
    #plt.imshow(etal1)
    #plt.subplot(1,3,3)
    #plt.imshow(fix1)
    #plt.show()

    #err2=load_image("cv04_f02.bmp")
    #etal2=load_image("cv04_e02.bmp")
    #fix2=correction(err2, etal2)
    #plt.figure("Second")
    #plt.subplot(1,3,1)
    #plt.imshow(err2)
    #plt.subplot(1,3,2)
    #plt.imshow(etal2)
    #plt.subplot(1,3,3)
    #plt.imshow(fix2)
    #plt.show()

    #rentgen=load_image("cv04_rentgen.bmp")
    #hist=get_hist(rentgen)
    #plt.figure("Third")
    #plt.subplot(2,2,1)
    #plt.imshow(rentgen)
    #plt.subplot(2,2,2)
    #plt.plot(hist)
    #new_rentgen=hist_aprox(rentgen, hist)
    #plt.subplot(2,2,3)
    #plt.imshow(new_rentgen)
    #new_hist=get_hist(new_rentgen)
    #plt.subplot(2,2,4)
    #plt.plot(new_hist)
    #plt.show()
    #print("done")

    img=load_image("cv04c_robotC.bmp")
    (spectrum, shifted_spectrum)=get_dft(img)
    plt.subplot(1, 2, 1)
    plt.imshow(np.log(spectrum), cmap='jet')
    plt.colorbar()
    plt.subplot(1, 2, 2)
    plt.imshow(np.log(shifted_spectrum), cmap='jet')
    plt.colorbar()
    plt.show()

    ##asi spatne
    filter_img(img) 