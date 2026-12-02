"""Polarity-independent outer wall evidence in a plane normal to growth."""
import numpy as np
from scipy import ndimage as ndi


class AnnularGuide:
    def __init__(self, voxel_um):
        spacing = self.spacing = max(1., 8./voxel_um)
        radii = np.arange(max(3,np.ceil(100/(spacing*voxel_um))),
                          np.floor(400/(spacing*voxel_um))+1)
        self.half = int(radii[-1])+10 if len(radii) else 0
        h = self.half
        self.grid = np.mgrid[-h:h+1,-h:h+1]*spacing
        angles = np.arange(48)*np.pi/24
        self.sy,self.sx = np.sin(angles),np.cos(angles)
        offsets = self.offsets = np.vstack(([0,0],np.mgrid[-7:8:2,-7:8:2].reshape(2,-1).T))
        self.coords = np.stack([h+offsets[:,k,None,None]+radii[None,:,None]*d
                                for k,d in enumerate((self.sy,self.sx))])
        self.seed = self.last = self.point = self.normal = None

    def locate(self,volume,center,direction):
        if not self.half:
            return None
        u = np.cross(direction,np.eye(3)[np.argmin(abs(direction))])
        u /= np.linalg.norm(u)
        v = np.cross(direction,u)
        coords = center[:,None,None]+u[:,None,None]*self.grid[0]+v[:,None,None]*self.grid[1]
        if isinstance(volume,np.ndarray):
            plane = ndi.map_coordinates(volume,coords,output=float,order=1,mode="constant",cval=np.nan)
        else:
            shape = np.array(volume.shape)
            lo = np.clip(np.floor(coords.min(axis=(1,2))).astype(int),0,shape-1)
            hi = np.clip(np.ceil(coords.max(axis=(1,2))).astype(int),0,shape-1)
            box = np.asarray(volume[tuple(slice(a,b+1) for a,b in zip(lo,hi))],dtype=float)
            plane = ndi.map_coordinates(box,coords-lo[:,None,None],order=1,mode="constant",cval=np.nan)
        # Never turn the edge of the acquisition into a circular wall.
        if not np.isfinite(plane).any():
            return None
        valid = ndi.minimum_filter(np.isfinite(plane),size=9)
        plane = np.nan_to_num(plane)
        gy,gx = np.gradient(ndi.gaussian_filter(plane,1.4))
        radial = (ndi.map_coordinates(gy,self.coords,order=1)*self.sy+
                  ndi.map_coordinates(gx,self.coords,order=1)*self.sx)
        support = ndi.map_coordinates(valid.astype(float),self.coords,order=1)>.999
        noise = np.median(np.hypot(gy[valid],gx[valid])) if valid.any() else np.inf
        votes = []
        for sign in (-1,1):
            strongest = ndi.maximum_filter1d(np.where(support,sign*radial,-np.inf),3,axis=1)
            sectors = strongest.reshape(*radial.shape[:2],8,6).mean(axis=-1)
            opposite = np.minimum(sectors[:,:,:4],sectors[:,:,4:])
            # At least three of four opposing pairs must support one polarity.
            votes.append(np.sort(opposite,axis=-1)[:,:,1].max(axis=1))
        score = np.maximum(*votes)
        winner = score.argmax()
        strength = score[winner]
        if not np.isfinite(strength) or strength <= max(1e-8,2*noise,.035*np.ptp(plane[valid])):
            return None
        rivals = np.linalg.norm(self.offsets-self.offsets[winner],axis=1)>=5
        if score[rivals].max() >= .88*strength:
            return None
        dy,dx = self.offsets[winner]*self.spacing
        return center+dy*u+dx*v

    def propose(self,volume,pos,direction,axis,index):
        if self.seed is None:
            self.seed = pos.copy()
        if self.last is None or np.linalg.norm(pos-self.last)>=5 or direction@self.normal<.85:
            # At startup the first lateral correction can dominate the short tangent.
            normal = (self.normal+direction if self.point is not None and
                      np.linalg.norm(pos-self.seed)<10 and self.normal@direction>.7 else direction.copy())
            normal /= np.linalg.norm(normal)
            self.last,self.normal = pos.copy(),normal
            self.point = self.locate(volume,pos+normal*3,normal)
        if self.point is None or abs(self.normal[axis])<.3:
            return None
        center = self.point+(index-self.point[axis])/self.normal[axis]*self.normal
        return np.delete(center,axis)
