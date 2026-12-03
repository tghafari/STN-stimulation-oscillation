"""Fixed 2-D EasyCap schematic geometry, digitized from supplied cap diagram.

Plotting only: not measured 3-D electrode coordinates. Nose up, left on left.
Coordinates use the printed electrode label centers, not channel numbers.
"""
import numpy as np
import matplotlib.pyplot as plt

_ROWS = [
    (100, "Fp1 Fp2", [242,374]),
    (132, "AF7 AF3 AFz AF4 AF8", [181,239,304,369,428]),
    (179, "F7 F5 F3 F1 Fz F2 F4 F6 F8", [139,175,221,260,304,345,397,432,478]),
    (218, "FT9 FT10", [59,558]),
    (244, "FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8", [102,157,204,258,304,358,405,459,503]),
    (302, "T7 C5 C3 C1 Cz C2 C4 C6 T8", [99,143,202,249,304,358,405,463,516]),
    (383, "TP9 TP10", [55,554]),
    (357, "TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8", [104,154,202,254,304,354,402,454,503]),
    (409, "P7 P5 P3 P1 Pz P2 P4 P6 P8", [134,174,215,261,304,346,391,433,474]),
    (463, "PO7 PO3 POz PO4 PO8", [181,239,304,368,427]),
    (504, "O1 Oz O2", [239,304,369]),
]
# Refine staggered rows to match the schematic rather than a rectangular grid.
_PIXELS = {ch:(x,y) for y,names,xs in _ROWS for ch,x in zip(names.split(),xs)}
for ch,y in {"AF3":142,"AFz":145,"AF4":142,"F5":185,"F3":194,"F1":195,
             "Fz":196,"F2":196,"F4":192,"F6":186,"FT7":237,"FT8":237,
             "FC1":250,"FC2":250,"TP7":367,"TP8":367,"P7":425,"P8":425,
             "P5":416,"P6":416,"PO7":473,"PO8":473,"Oz":512}.items():
    _PIXELS[ch]=(_PIXELS[ch][0],y)
# Fpz is the ground in the supplied drawing, not a recording electrode.
def cap_positions(channels):
    lookup = {k.casefold():v for k,v in _PIXELS.items()}
    missing = [ch for ch in channels if ch.casefold() not in lookup]
    if missing:
        raise ValueError("Channels absent from EasyCap schematic: " + ", ".join(missing))
    return np.array([[(lookup[ch.casefold()][0]-304)/262,
                      (302-lookup[ch.casefold()][1])/262] for ch in channels])

def cap_tfr(data, times, frequencies, title, limits, aligned=False):
    channels = list(data)
    xy = cap_positions(channels)
    fig = plt.figure(figsize=(25,23))
    # Use identical fixed centers for every condition and participant subset.
    # Width/height chosen using the minimum pairwise separation in the full cap.
    full = cap_positions(list(_PIXELS))
    delta = np.abs(full[:,None,:]-full[None,:,:])
    separation = np.max(delta,axis=2)
    np.fill_diagonal(separation,np.inf)
    side = float(separation.min()) * .78
    for ch,(x,y) in zip(channels,xy):
        w,h = side*.39,side*.42
        ax=fig.add_axes([.46+x*.39-w/2,.49+y*.42-h/2,w,h])
        arr,t = data[ch] if times is None else (data[ch],times)
        ax.imshow(arr,origin="lower",aspect="auto",
                  extent=[t[0],t[-1],frequencies[0],frequencies[-1]],
                  cmap="RdBu_r",vmin=limits[0] if limits else None,
                  vmax=limits[1] if limits else None)
        ax.axvline(0,color="k",ls="--",lw=.4)
        if aligned: ax.axhline(0,color="k",ls="--",lw=.5)
        ax.set_title(ch,fontsize=8,pad=1)
        ax.tick_params(labelsize=5,length=2,pad=1)
    fig.suptitle(title)
    if limits:
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        cax=fig.add_axes([.925,.2,.015,.6])
        fig.colorbar(ScalarMappable(norm=Normalize(*limits),cmap="RdBu_r"),cax=cax)
    return fig
