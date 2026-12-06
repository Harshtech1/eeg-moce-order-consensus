"""Historical 5 fps experiment audio features (unchanged numerical implementation)."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, stft

def audio(path):
    sr,x=wavfile.read(path)
    assert sr==44100 and x.ndim==1 and np.isfinite(x).all()
    x=resample_poly(x.astype(float),160,441)[:320000]
    assert len(x)==320000
    _,_,z=stft(x,fs=16000,window='hann',nperseg=400,noverlap=80,nfft=512,boundary=None,padded=False)
    hz=700*(10**(np.linspace(0,2595*np.log10(1+8000/700),130)/2595)-1)
    f=np.fft.rfftfreq(512,1/16000)
    bank=np.maximum(0,np.minimum((f[None,:]-hz[:-2,None])/(hz[1:-1]-hz[:-2])[:,None],
                                (hz[2:,None]-f[None,:])/(hz[2:]-hz[1:-1])[:,None]))
    a=np.log(np.maximum(bank@abs(z)**2,1e-10))
    assert a.shape[1]<=1024
    return np.pad(a,((0,0),(0,1024-a.shape[1])),constant_values=np.log(1e-10))
