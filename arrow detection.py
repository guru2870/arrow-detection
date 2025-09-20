import cv2
import numpy as np

minarea=300 #it is to avoid unwanted noise in the images
fcaptur=cv2.VideoCapture(0)

while True:
    bool,frame=fcaptur.read()
    if not bool:
        print("Failed to capture the frame")
        break

    gframe=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    gaussian=cv2.GaussianBlur(gframe,(5,5),0)
    #there are different types of smoothing or blurring images 
    #enhancedd version from normal threshold can be used to enhance SAR(synthetic aperture ratio) images
    #it is used to blur the image to get image without and noise or unwanted grains in the images

    contrast=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
    #an image processing technique that enhances local contrast by applying histogram equalization to small, local regions of an image
    #cliplimit-This parameter sets the threshold for contrast limiting. By default value is 40. 
    #titlegridsize-It is used to divide the image into grids for applying CLAHE. It sets the number of rows and columns. By default this is 8x8.
    enhancedframe=contrast.apply(gaussian)
    #apply the contast layer to the image

    thresh = cv2.adaptiveThreshold(enhancedframe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    #Otsu's algorithm tries to find a threshold value (t) which minimizes the weighted within-class variance

    '''kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.dilate(thresh, kernel, iterations=1)
    #dilation is a morphological operation that adds pixels to the boundaries of objects in an image.
    #The number of pixels added to the boundaries is determined by the size and shape of the structuring element used for dilation.'''

    contours,_ =cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    #contours - a curve joining all the continuous points (along the boundary)
    #RETR_EXTERNAL - mode -retrieves all of the contours and reconstructs a full hierarchy of nested contours.
    #CHAIN_APPROX_SIMPLE - method -compresses horizontal, vertical,
    #  and diagonal segments and leaves only their end points. For example, an up-right rectangular contour is encoded with 4 points.

    direction="NOTDEFINED"  
    crtdetection=0 

    for i in contours:
        ar=cv2.contourArea(i)#to find the area of the founded countour shapes
        if ar>minarea:#to avoid noise particles
            aprx = cv2.approxPolyDP(i, 0.01 * cv2.arcLength(i,True), closed=True)
            #approxPolyDP - which reduces the number of points in a contour while maintaining its general shape.
            #arcLength - used to calculate the perimeter of a contour or the length of a curve.
            if 5 <= len(aprx) <= 8:
                x,y,width,height=cv2.boundingRect(i)
                cropped=thresh[y:y+height,x:x+width]
                halfofwidth = width // 2
                leftsidepixels = np.sum(cropped[:,:halfofwidth])/255
                rightsidepixels = np.sum(cropped[:,halfofwidth:])/255

                if leftsidepixels>rightsidepixels * 1.2:
                    dir = "RIGHT"
                elif rightsidepixels > leftsidepixels * 1.2:
                    dir = "LEFT"
                else:
                    dir = "UNKNOWN"

                total_pixels = leftsidepixels + rightsidepixels
                if total_pixels > 0:
                    diff = abs(leftsidepixels - rightsidepixels) / total_pixels
                    confi = diff
                    if confi > 0.15 and confi > crtdetection:  
                        crtdetection = confi
                        direction = dir

                label = f"{dir} ({confi:.2f})"
                cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    print(direction)

    if crtdetection > 0:
        cv2.putText(frame, f"Decision: {direction} ({crtdetection:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow('Improved Arrow Detection (Low Light/Distant)', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

fcaptur.release()
cv2.destroyAllWindows()

