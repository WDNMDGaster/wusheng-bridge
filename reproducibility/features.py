"""Record-only EEG features; never use labels/session names as predictors."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.covariance import oas

CHANNELS=('FZ','C3','CZ','C4')


def wave_from_record(record):
    names=[c['label'].strip().upper() for c in record['channels']]
    if record.get('simulated') or float(record['sampling_hz'])!=300 or not set(CHANNELS).issubset(names):
        raise ValueError('Requires real 300Hz Fz/C3/Cz/C4 EEG')
    start=np.searchsorted(record['timestamps'],record['events']['imagery_start'])
    wave=np.asarray(record['samples'])[start:start+900,[names.index(c) for c in CHANNELS]].T
    if wave.shape!=(4,900) or not np.isfinite(wave).all() or np.any(np.ptp(wave,axis=1)==0):
        raise ValueError('Invalid or incomplete original trial')
    return wave


def children(wave,depth):
    n=wave.shape[-1];hz=np.fft.rfftfreq(n,1/300)
    parents=[(wave,np.flatnonzero((hz>=4)&(hz<38)))]
    for _ in range(depth):
        output=[]
        for signal,bins in parents:
            fft=np.fft.rfft(signal)
            for group in np.array_split(bins,2):
                if not len(group):raise ValueError('Insufficient frequency bins')
                masked=np.zeros_like(fft);masked[:,group]=fft[:,group]
                output.append((np.fft.irfft(masked,n=n),group))
        parents=output
    return [p[0] for p in parents]


def extract(wave,key):
    window,reference,kind,depth=key.split(':');depth=int(depth)
    w=wave.copy()
    if window=='middle':w=w[:,150:750]
    elif window=='early':w=w[:,:600]
    elif window=='late':w=w[:,300:900]
    if reference=='average':w=w-w.mean(axis=0,keepdims=True)
    result=[]
    if kind in ('fft','shape'):
        for child in children(w,depth):
            if kind=='shape':child=(child-child.mean(1,keepdims=True))/child.std(1,keepdims=True).clip(1e-12)
            for part in np.array_split(child,5,axis=1):
                corr=np.nan_to_num(np.corrcoef(part)[np.triu_indices(4,1)])
                if kind=='fft':result.extend(np.r_[np.log((part**2).mean(1).clip(1e-20)),corr])
                else:result.extend(np.r_[part.std(1),np.abs(np.diff(part,axis=1)).mean(1),np.abs(part).max(1),corr])
    elif kind=='cov':
        for low,high in [(4,38),(4,8),(8,13),(13,20),(20,38)]:
            filtered=sosfiltfilt(butter(3,(low,high),fs=300,btype='bandpass',output='sos'),w)
            for part in np.array_split(filtered,depth,axis=1):
                cov,_=oas(part.T);cov=cov/np.trace(cov)
                values,vectors=np.linalg.eigh(cov)
                logged=(vectors*np.log(values.clip(1e-12)))@vectors.T
                result.extend(logged[np.triu_indices(4)])
    else:raise ValueError('Unknown feature kind')
    value=np.asarray(result,dtype=np.float64)
    if not np.isfinite(value).all():raise ValueError('Non-finite features')
    return value


def feature_keys():
    return [f'{window}:{reference}:{kind}:{depth}'
            for window in ('full','middle','early','late')
            for reference in ('original','average')
            for kind,depths in [('fft',range(1,7)),('shape',range(1,5)),('cov',(1,3,5))]
            for depth in depths]
