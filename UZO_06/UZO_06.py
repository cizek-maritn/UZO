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
    shifted_spectrum=np.log(np.fft.fftshift(spectrum))

    return shifted_spectrum

def laplace(gs):
    mat=np.array(([1, 1, 1], [1, -8, 1], [1, 1, 1]))
    new_gs=cv2.Laplacian(gs, cv2.CV_16S, ksize=3)
    return new_gs

def sobel_edge_detector(img):
    grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0)
    grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1)
    grad = np.sqrt(grad_x**2 + grad_y**2)
    return grad

def kirsch_filter(gray):
    kernelG1 = np.array([[ 5,  5,  5], [-3,  0, -3], [-3, -3, -3]], dtype=np.float32)
    kernelG2 = np.array([[ 5,  5, -3], [ 5,  0, -3], [-3, -3, -3]], dtype=np.float32)
    kernelG3 = np.array([[ 5, -3, -3], [ 5,  0, -3], [ 5, -3, -3]], dtype=np.float32)
    kernelG4 = np.array([[-3, -3, -3], [ 5,  0, -3], [ 5,  5, -3]], dtype=np.float32)
    kernelG5 = np.array([[-3, -3, -3], [-3,  0, -3], [ 5,  5,  5]], dtype=np.float32)
    kernelG6 = np.array([[-3, -3, -3], [-3,  0,  5], [-3,  5,  5]], dtype=np.float32)
    kernelG7 = np.array([[-3, -3,  5], [-3,  0,  5], [-3, -3,  5]], dtype=np.float32)
    kernelG8 = np.array([[-3,  5,  5], [-3,  0,  5], [-3, -3, -3]], dtype=np.float32)

    g1 = cv2.filter2D(gray, cv2.CV_32F, kernelG1)
    g2 = cv2.filter2D(gray, cv2.CV_32F, kernelG2)
    g3 = cv2.filter2D(gray, cv2.CV_32F, kernelG3)
    g4 = cv2.filter2D(gray, cv2.CV_32F, kernelG4)
    g5 = cv2.filter2D(gray, cv2.CV_32F, kernelG5)
    g6 = cv2.filter2D(gray, cv2.CV_32F, kernelG6)
    g7 = cv2.filter2D(gray, cv2.CV_32F, kernelG7)
    g8 = cv2.filter2D(gray, cv2.CV_32F, kernelG8)

    magn = cv2.max(g1, cv2.max(g2, cv2.max(g3, cv2.max(g4, cv2.max(g5, cv2.max(g6, cv2.max(g7, g8)))))))
    return magn

if __name__ == '__main__':
    orig=load_image("cv06_robotC.bmp")
    orig_dft=get_dft(orig)
    lap=laplace(orig)
    lap_dft=get_dft(lap)
    sob=sobel_edge_detector(orig)
    sob_dft=(get_dft(sob))
    kirsch=kirsch_filter(orig)
    kirsch_dft=get_dft(kirsch)

    plt.subplot(2,2,1)
    plt.imshow(orig, cmap="gray")
    plt.subplot(2,2,2)
    plt.imshow(orig_dft, cmap="jet")
    plt.colorbar()
    plt.subplot(2,2,3)
    plt.imshow(lap, cmap="jet")
    plt.colorbar()
    plt.subplot(2,2,4)
    plt.imshow(lap_dft, cmap="jet")
    plt.colorbar()
    plt.show()

    plt.subplot(2,2,1)
    plt.imshow(orig, cmap="gray")
    plt.subplot(2,2,2)
    plt.imshow(orig_dft, cmap="jet")
    plt.colorbar()
    plt.subplot(2,2,3)
    plt.imshow(sob, cmap="jet")
    plt.colorbar()
    plt.subplot(2,2,4)
    plt.imshow(sob_dft, cmap="jet")
    plt.colorbar()
    plt.show()

    plt.subplot(2,2,1)
    plt.imshow(orig, cmap="gray")
    plt.subplot(2,2,2)
    plt.imshow(orig_dft, cmap="jet")
    plt.colorbar()
    plt.subplot(2,2,3)
    plt.imshow(kirsch, cmap="jet")
    plt.colorbar()
    plt.subplot(2,2,4)
    plt.imshow(kirsch_dft, cmap="jet")
    plt.colorbar()
    plt.show()