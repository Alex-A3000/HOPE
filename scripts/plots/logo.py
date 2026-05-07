# Code to add logo
def add_logo(ax,pos=[],loc='upper right',alpha=0):
    from matplotlib.offsetbox import TextArea, DrawingArea, OffsetImage, AnnotationBbox
    import matplotlib.image as mpimg
    loc_dict={'upper right':[0.8,0.85],'upper left':[0.2,0.85],'lower right':[0.8,0.15],'lower left':[0.2,0.15],'center right':[0.8,0.5],'center left':[0.2,0.5],'upper center':[0.5,0.85],'lower center':[0.5,0.15]}
    logo = mpimg.imread('logo_from_vector.png')
    imagebox = OffsetImage(logo, zoom=0.5,interpolation='bicubic')
    if pos==[]:
        pos=loc_dict[loc]
    coords=ax.transData.inverted().transform(ax.transAxes.transform(pos))
    ab = AnnotationBbox(imagebox, coords,frameon=True,bboxprops=dict(color='white',alpha=alpha))
    ax.add_artist(ab)
