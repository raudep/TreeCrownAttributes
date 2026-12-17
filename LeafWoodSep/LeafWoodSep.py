import numpy as np
from lewos import lewos
import laspy
import os

os.chdir("//storage-ume.slu.se/home$/rads0001/My Documents/TreeCrownAttributes/Data")

def write_las(arr, path, scale=0.001, epsg=None):
    """arr: (n, 4) array of X, Y, Z, intensity"""
    xyz = arr[:, :3]
    intensity = arr[:, 3]

    header = laspy.LasHeader(point_format=6, version="1.4")
    header.offsets = np.floor(xyz.min(axis=0))
    header.scales = np.array([scale, scale, scale])  # 1 mm precision

    if epsg is not None:
        header.add_crs(laspy.CRS.from_epsg(epsg))  # needs pyproj

    las = laspy.LasData(header)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]
    las.intensity = np.clip(np.round(intensity), 0, 65535).astype(np.uint16)

    las.write(path)

Spruces =  os.listdir("Trees/Spruce")
Birches = os.listdir("Trees/Birch")

for i in Spruces:
    
    las = laspy.read("Trees/Spruce/"+i)
    pts = np.vstack([las.x, las.y, las.z,las.intensity]).T

    forrun = pts[:,[0,1,2]]

    labels = lewos(forrun, ft_threshold=0.35)

    wood = pts[labels == 1]
    leaf = pts[labels == 0]
    
    write_las(wood, "Trees/Spruce/"+i[0:len(i)-4]+"_wood.laz")
    write_las(leaf, "Trees/Spruce/"+i[0:len(i)-4]+"_leaf.laz")

for j in Birches:
    
    las = laspy.read("Trees/Birch/"+j)
    pts = np.vstack([las.x, las.y, las.z,las.intensity]).T

    forrun = pts[:,[0,1,2]]

    labels = lewos(forrun, ft_threshold=0.35)

    wood = pts[labels == 1]
    leaf = pts[labels == 0]
    
    write_las(wood, "Trees/Birch/"+j[0:len(j)-4]+"_wood.laz")
    write_las(leaf, "Trees/Birch/"+j[0:len(j)-4]+"_leaf.laz")
