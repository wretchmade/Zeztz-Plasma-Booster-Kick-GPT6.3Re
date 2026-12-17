"""Expand the bundled electrical tracks into editable, time-indexed Blender geometry.
Example: blender -b --factory-startup -P unroll.py -- charge impact
No third-party modules or executable content in the blend files are needed.
"""
from pathlib import Path
import json,io,lzma,sys
import bpy
import numpy as np

ROOT=Path(__file__).resolve().parent
TAGS=('charge','dash','ascent','omen','impact','seven')
def tracks(tag):
 """The fourth column is the radius in metres. Entry columns specify exposure,
 material index, first knot, knot count, and measured length in 0.1 mm units."""
 if tag not in TAGS:raise ValueError(tag)
 path=ROOT/'tracks'/(tag+'.npz.xz')
 with np.load(io.BytesIO(lzma.decompress(path.read_bytes())),allow_pickle=False)as z:
  entries=z['path'].T.copy();labels=z['labels'].tolist()
  words=np.ascontiguousarray(z['delta'].transpose(0,2,1)).view('<i4').reshape(3,-1)
  xyz=(np.cumsum(words,axis=1,dtype=np.int64).T*1e-5).astype('f')
  radii=np.ascontiguousarray(z['widths'].T).view('<f2').reshape(-1).astype('f')
 assert len(xyz)==len(radii)==int(entries[:,3].sum())
 assert (entries[:,3]>=2).all() and (radii>0).all() and np.isfinite(xyz).all()
 return entries,labels,xyz,radii

def new_mesh(label,rows,xyz,radii):
 m=bpy.data.meshes.new(label+' / knots')
 if len(rows)==0:return m
 frames,_,starts,counts,_=rows.T
 n=int(counts.sum())
 idx=np.arange(n,dtype='i')+np.repeat(starts-counts.cumsum()+counts,counts)
 edge=np.ones(n,dtype=bool)
 edge[counts.cumsum()-1]=False
 edge=np.flatnonzero(edge).astype('i')
 m.vertices.add(n)
 m.vertices.foreach_set('co',np.ascontiguousarray(xyz[idx],'f').ravel())
 m.edges.add(len(edge))
 m.edges.foreach_set('vertices',np.stack([edge,edge+1],axis=1).ravel())
 f=m.attributes.new('Exposure','INT','POINT')
 f.data.foreach_set('value',np.ascontiguousarray(np.repeat(frames,counts),'i'))
 r=m.attributes.new('Radius_m','FLOAT','POINT')
 r.data.foreach_set('value',np.ascontiguousarray(radii[idx],'f'))
 m.update()
 return m

def insert(scene,tag,lo=None,hi=None):
 e,labels,xyz,radii=tracks(tag)
 if lo is None:lo=int(e[:,0].min())
 if hi is None:hi=int(e[:,0].max())
 sel=e[(e[:,0]>=lo)&(e[:,0]<=hi)]
 if not len(sel):raise ValueError('No traces in that range')
 objs={o['arc_channel']:o for o in scene.objects if 'arc_channel' in o}
 assert set(objs)==set(labels)
 for mid,name in enumerate(labels):
  obj=objs[name];old=obj.data
  m=new_mesh(name,sel[sel[:,1]==mid],xyz,radii)
  m.materials.append(old.materials[0]);obj.data=m
  if old.users==0:bpy.data.meshes.remove(old)
 scene.frame_start=lo;scene.frame_end=hi
 scene['arc_coverage']=f'{lo} - {hi}'
 scene.frame_set(max(lo,min(int(scene['hero_frame']),hi)))
 bpy.context.view_layer.update()
 return e

def bake(tag):
 if tag not in TAGS:raise ValueError(tag)
 out=ROOT/'expanded'/(tag.title()+'-Full.blend')
 if out.exists():raise FileExistsError('Move the existing output first: '+str(out))
 out.parent.mkdir(exist_ok=True)
 bpy.ops.wm.open_mainfile(filepath=str(ROOT/(tag.title()+'.blend')),load_ui=False,use_scripts=False)
 scene=bpy.context.scene
 e=insert(scene,tag)
 bpy.context.preferences.filepaths.save_version=0
 bpy.context.preferences.filepaths.file_preview_type='NONE'
 bpy.ops.wm.save_as_mainfile(filepath=str(out),check_existing=False,relative_remap=False,compress=True)
 print('EXPANDED',tag,len(e),'traces',int(e[:,3].sum()),'points',out,flush=True)
if __name__=='__main__':
 args=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else []
 if not args:raise SystemExit('Choose one or more tracks after -- : '+' '.join(TAGS))
 for tag in args:bake(tag)
