"""Read the native camera's fixed-pitch 'ms' burn-in independently of the frame map."""
import cv2
import numpy as np


def glyph(frame, column):
    x = 981-9*column
    image = frame[80:99,x:x+9]
    if image.ndim == 3:
        image = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    f = image.astype(np.float32)
    top,bottom = f[:3].mean(axis=0),f[-3:].mean(axis=0)
    base = top[None,:]+np.arange(2,15,dtype=np.float32)[:,None]/16*(bottom-top)[None,:]
    return (f[3:16]-base).ravel()


def read_clock(path, count):
    # Manually legible exemplars from this 1014 recorder, including 300 ms and 800 ms.
    examples = {0:"0",1:"15",2:"25",3:"40",5:"65",6:"75",7:"90",24:"300",64:"800"}
    cap = cv2.VideoCapture(str(path))
    exemplars = [[] for _ in range(10)]
    for i,label in examples.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES,i)
        ok,im = cap.read()
        if not ok:
            raise ValueError("Timestamp reference image unavailable")
        for col,character in enumerate(label[::-1]):
            exemplars[int(character)].append(glyph(im,col))
    templates = np.stack([np.median(samples,axis=0) for samples in exemplars])
    templates -= templates.mean(axis=1,keepdims=True)
    templates /= np.linalg.norm(templates,axis=1,keepdims=True)
    cap.release()
    cap = cv2.VideoCapture(str(path))
    result = np.full(count,-1,dtype=int)
    for i in range(count):
        ok,im = cap.read()
        if not ok:
            raise ValueError("Unexpected EOF reading burn-in")
        digits = []
        for col in range(6):
            v = glyph(im,col)
            if np.percentile(v,90)-np.percentile(v,10)<5:
                break
            v -= v.mean()
            score = templates @ v / max(np.linalg.norm(v),1.)
            order = np.argsort(score)
            if score[order[-1]] < .88 or score[order[-1]]-score[order[-2]] < .025:
                digits = []
                break
            digits.append(int(order[-1]))
        if digits and (len(digits)==1 or digits[-1]!=0):
            result[i] = sum(d*10**j for j,d in enumerate(digits))
    cap.release()
    return result
