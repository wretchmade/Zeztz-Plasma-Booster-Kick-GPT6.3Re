"""Regenerate the full vegetation of the two exterior sets inside Blender.
Run with -- plant, -- portal or both. No pip, downloads or auto-run needed.
The original project with preview-density foliage is never overwritten.
"""
from pathlib import Path
from math import sin, cos, tau, sqrt, radians, degrees
import sys, os, json, math, random, re
import bpy
import numpy as np
from mathutils import Vector as V, Quaternion as Q
D=Path(__file__).resolve().parent
Z=V((0.,0.,1.))
def qz(deg):return Q(Z,radians(deg))
def replace(obj,vertices,faces):
 old=obj.data
 m=bpy.data.meshes.new(obj.name+'  /  Full')
 m.from_pydata(vertices,[],faces)
 for mat in old.materials:m.materials.append(mat)
 m.update()
 assert len(m.vertices)==obj['plants_full_vertices'],(obj.name,len(m.vertices))
 obj.data=m
 return obj
def change(obj,temp):
 assert len(temp.data.vertices)==obj['plants_full_vertices'],obj.name
 obj.data=temp.data
 bpy.data.objects.remove(temp,do_unlink=True)
def shrubs(plant):
 if plant:
  rr=random.Random(2279)
  # Continue the yard's survey stream after laying the asphalt.
  for _ in range(4972):rr.random()
  u=rr.uniform
  points=[((u(-1.,10.),u(23.,27.9),u(.929,2.134)),(u(.81,2.286),u(.96,1.911),u(.643,1.37)))for j in range(65)]
  yardgreens('Hedge',points,5,1389,1.371,1192)
 else:
  canopy=json.loads((D/'canopy.json').read_text(encoding='utf8'))
  yardgreens('Tree | shadow',canopy['Tree | shadow'],6,14316,1.986,209)
  yardgreens('Tree | sky rim',canopy['Tree | sky rim'],6,13863,1.26,132)
def yardgreens(label,clusters,palette,seed=326,r=1.,n=290):
    # Three-dimensional sprays, in compact meshes per albedo.
    rng=random.Random(seed);U=rng.uniform
    color=list(range(palette))
    vv=[[] for m in color];ff=[[] for m in color]
    for k,(pos,radius) in enumerate(clusters):
        for j in range(n):
            a=U(0.,tau);v=U(-1.,1.)
            d=V((sqrt(1.-v*v)*cos(a),sqrt(1.-v*v)*sin(a),v))
            s=U(.0,1.)**.34
            l=min(len(color)-1,max(0,int((s*.539+v*.277+U(-.366,.412))*len(color))))
            p=V(pos)+V(radius)*d*s
            v1=V((cos(a),sin(a),U(-1.,1.2)))*U(.031,.164)*r
            h=qz(degrees(a))@V((0.,U(.009,.044),U(-.021,.023)))*r
            h0=p+v1*.485
            ix=len(vv[l])
            vv[l].extend([p,h0+h,h0-h,p+v1,h0+.017*r*Z])
            ff[l].extend([(ix+4,ix,ix+2),(ix+4,ix+2,ix+3),(ix+4,ix+3,ix+1),(ix+4,ix+1,ix)])
    for m,p,f in zip(color,vv,ff):
        if len(f):replace(bpy.data.objects[label+('.%03d'%m if m else '')],p,f)

# Main banks share the source animation curves of the smaller meshes.
def growth14(seed=72452):
    reedkeys=[]
    rng=np.random.default_rng(seed)
    r=rng.random
    for side in (-1,1):
        obj=bpy.data.objects['Grass | '+('south' if side<0 else 'north')]
        palette=list(obj.data.materials)
        action=obj.data.shape_keys.animation_data
        info=(action.action,action.action_slot) if action and action.action else None
        # Connected groups of blades for a range of heights and ages.
        N=8491
        cx=side*(1.728+r(N)**1.178*8.516)
        cy=8.345+r(N)*8.813
        cluster=.34*np.sin(3.6*cx+cy*.87)+.351*np.cos(.27*cy-2.73*cx)+.246*np.sin(5.544*cy+2.97*cx)
        height=np.clip((abs(cx)-1.844)*1.12,.047,1.)
        height*=(.399+.243*cluster+.181*r(N))*(.247+.776*np.clip((cy-10.012)*.531,.0,1.))
        if side>0:height*=.89*np.clip((cy-9.641)*.674,.132,1.)
        if side<0:height*=.956
        drift=.33*cluster+r(N)
        M0=5
        n=N*M0
        cx=np.repeat(cx,M0);cy=np.repeat(cy,M0);cluster=np.repeat(cluster,M0)
        x=cx+.108*(r(n)-.5);y=cy+.091*(r(n)-.5)
        z=terrain(x,y)-.011
        if side>0:z-=.147*np.clip((10.541-y)*.933,.0,1.)
        base=np.c_[x,y,z]
        length=np.repeat(height,M0)*(.414+.774*r(n))+.076*r(n)
        a=tau*r(n)
        # Triangular tips, with an arched stem and increasing bow on long blades.
        angle=.078+r(n)*.719
        along=np.c_[np.cos(a),np.sin(a),r(n)*.031]
        sideways=np.c_[np.sin(a),-np.cos(a),.43*r(n)]
        width=.0031+.0102*r(n)
        bend=length[:,None]*angle[:,None]*along
        up=length[:,None]*np.array([0.,0.,1.])
        knee=base+up*.628+bend*.226
        top=base+up*(1.-angle[:,None]**2*.143)+bend
        l=sideways*width[:,None]
        points=np.stack([base-l,base+l,knee-l*.726,knee+l*.726,top],1)
        verts=points.reshape(-1,3)
        faces=(np.arange(n)[:,None,None]*5+np.array([[0,1,3],[0,3,2],[2,3,4]])).reshape(-1,3)
        color=np.clip((1.711+r(n)*4.651+cluster*1.665+np.sin(cy*3.116)*1.17+
              np.clip(3.2-abs(cx),0.,1.)*2.832).astype(int),0,len(palette)-1)
        o=replace(obj,verts.tolist(),faces.tolist())
        o.data.polygons.foreach_set('material_index',np.repeat(color,3).astype('i'))
        # A travelling pressure wave. Displacement depends on the distance
        # from the impact. Roots stay fixed and the tips lag, then rebound.
        o.shape_key_add(name='Still air',from_mix=False)
        distance=np.sqrt((x+.297)**2+(y-10.982)**2)
        lateral=(base-[-.297,10.982,0.]);lateral[:,2]=0.
        strength=np.clip(1.391-.098*distance,.13,1.)
        outward=lateral/np.maximum(.1,distance[:,None])
        for k in range(2):
            q=o.shape_key_add(name='Blast | '+('near verge' if k==0 else 'outer bank'),from_mix=False)
            shell=np.clip((distance-4.31)/2.211,.0,1.)
            shell=1.-shell if k==0 else shell
            press=shell[:,None]*strength[:,None]*length[:,None]
            delta=press*(.838*outward-.897*angle[:,None]*along+.17*along-[0.,0.,.469])
            w=np.array([0.,0.,.441,.441,1.])[None,:,None]
            wave=points+w*delta[:,None,:]
            q.data.foreach_set('co',np.ascontiguousarray(wave.reshape(-1),dtype=np.float32))
            q.slider_min=-.327;q.slider_max=1.29
            reedkeys.append((q,k))
        q=o.shape_key_add(name='Lee / breathing',from_mix=False)
        wind=np.array([0.,0.,.442,.442,1.])[None,:,None]*length[:,None,None]*np.array([-.214,.014,-.033])[None,None,:]
        q.data.foreach_set('co',np.ascontiguousarray(points+wind,dtype=np.float32).ravel())
        q.slider_min=-1.;q.slider_max=1.
        reedkeys.append((q,2))


        if info is not None:
            act=o.data.shape_keys.animation_data_create()
            act.action=info[0]
            if info[1]:act.action_slot=info[1]
def getpoint():
 rec={'eye': [-0.3053159, 0.0, 0.7280243], 'rotation': [0.5967256, 0.8024219, -0.0023589, -0.0056741], 'shift': [0.0026810099370777607, 0.009146960452198982], 'lens': 26.5017032623291}
 f=rec['lens']/.075;e=V(rec['eye']);r=Q(rec['rotation']);cx=240.-480*rec['shift'][0];cy=135.+480*rec['shift'][1]
 def fn(x,y,d):
  v=r@V((x-cx,cy-y,-f))
  return e+v*((d-e.y)/v.y)
 return fn
class Bunch:
 def __init__(self):self.verts=[];self.faces=[];self.index=[]
 def face(self,inds,slot):self.faces.append(inds);self.index.append(slot)
 def pole(self,c,d,r,t,index):
  a=d-c
  if a.length<.00001:return
  a.normalize();b=a.orthogonal().normalized();p=b.cross(a).normalized()
  start=len(self.verts);ang=1.25663706
  for ctr,rd in ((c,r),(d,t)):
   self.verts.extend(ctr+(b*cos(ang*i)+p*sin(ang*i))*rd for i in range(5))
  for i in range(5):
   j=(i+1)%5;self.face((start+i,start+j,start+5+j,start+5+i),index)
 def sprout(self,base,d,b,tilt,index):
  i=len(self.verts)
  elbow=base+d*.52+tilt
  self.verts.extend([base-b*.44,base+b*.44,elbow-b,elbow+b,base+d])
  self.face((i,i+1,i+3,i+2),index)
  self.face((i+2,i+3,i+4),index)
 def finish(self,label,col,mats):
  m=bpy.data.meshes.new(label);m.from_pydata(self.verts,[],self.faces)
  for mat in mats:
   assert mat is not None,label
   m.materials.append(mat)
  m.polygons.foreach_set('material_index',np.asarray(self.index,'i'))
  m.update()
  o=bpy.data.objects.new(label,m);col.objects.link(o)
  print('GROW',label,len(m.vertices),len(m.polygons),flush=True)
  return o
def reeds(col):
 rng=random.Random(54233);u=rng.uniform
 A=getpoint()
 def rise(x,y):
  return .004+min(1.,max(0.,(y-7.467)/2.185))*(min(1.,max(0.,(abs(x)-1.911)/2.26))**.764*(.077+.562*min(1.,max(0.,(y-10.15)/4.813)))+min(1.,max(0.,(abs(x)-2.224)*2.))*(.039*sin(x*4.107+y*.286)+.021*sin(x*.433-y*5.49)+.019*sin(x*7.91+y*4.913)+.016*cos(14.51*x+8.611*y)))
 for label,configs in [('south',[(-10.,72.,9.31,10.718,231.,233.,561),(63.,122.,10.,12.31,235.,229.,363),(110.,164.,11.8,15.31,224.,243.,332),(15.,134.,9.46,11.27,249.,246.,361),(121.,192.,10.34,12.11,241.,263.,457)]),('north',[(318.,399.,11.71,13.51,236.,228.,318),(392.,493.,11.61,13.81,224.,215.,546),(340.,493.,10.2,12.161,247.,240.,592),(302.,406.,12.82,14.51,251.,235.,212)])]:
  g=bpy.data.objects['Grass | '+label]
  mats=list(g.data.materials)
  all_=Bunch()
  for u0,u1,d0,d1,a,b,count in configs:
   for _ in range(count):
    x=u(u0,u1);d=u(d0,d1)
    amt=(x-u0)/(u1-u0)
    top=a+(b-a)*amt+1.9*sin(x*.173)-2.141*cos(x*.049+d*.655)+u(-3.4,4.81)
    q=A(x,top,d);root=V((q.x,d,rise(q.x,d)-.028))
    width=u(.04,.149);ht=max(.07,q.z-root.z)
    shade=sin(q.y*4.43+q.x*.237)+.891*sin(q.x*1.871-d*.559)
    lean=u(-.236,.373)
    for j in range(8):
     a1=j*2.399+u(-.29,.38)
     normal=V((cos(a1),sin(a1),0.))
     base=root+u(.0,width)*normal
     h=ht*u(.353,1.037);force=h*u(.041,.398)
     drift=normal*force+V((h*lean,0.,h))
     mid=normal*(-.168*force)+V((0.,0.,.047*h))
     across=V((-normal.y,normal.x,.0))*u(.009,.0221)
     idx=int(np.clip(4.22+shade+u(-2.23,1.921)+(1.4 if 129.<x<186. else 0.),0.,8.))
     all_.sprout(base,drift,across,mid,idx)
    # Seed heads interrupt the silhouette of the concrete sill.
    if rng.random()<.26:
     d0_=V((lean*.372,.0,ht*.967))
     stem=root+d0_
     all_.sprout(root,d0_,V((.005,.001,0.)),V((-.011,.016,.041)),6)
     for j in range(6):
      ang=j*2.399;stem-=V((.001,.0,.018))
      all_.sprout(stem,V((cos(ang)*.053,sin(ang)*.037,.046)),V((.007,.009,0.)),V((-.005,.001,.01)),7)
  o=all_.finish('Verge | oat grass | '+label,col,mats)
  # All bends inherit the timings of the original two pressure fronts
  # and a lower-amplitude prevailing wind. Roots never leave the bank.
  a=np.asarray(all_.verts,'f').reshape((-1,5,3))
  ctr=(a[:,:1]+a[:,1:2])*.5
  stalk=(a-ctr)[:,:,2:3].clip(0.,2.)
  height=np.maximum(.011,stalk[:,4:5,:])
  falloff=stalk*(stalk/height)**.438
  right=1 if label=='north'else -1
  dist=np.maximum(.1,np.abs(ctr[:,:,0:1]))
  field=np.clip((dist-3.68)/2.058,.0,1.)
  o.shape_key_add(name='Root',from_mix=False)
  for ix,(name,delta)in enumerate([
   ('Blast | near verge',(1.-field)*np.array([.653*right,-.249,-.357])),
   ('Blast | outer bank',field*np.array([.613*right,-.171,-.303])),
   ('Lee / breathing',np.array([-.314,.039,-.047]))]):
   q=o.shape_key_add(name=name,from_mix=False)
   q.slider_min=-1.;q.slider_max=1.42
   q.data.foreach_set('co',np.ascontiguousarray(a+delta*falloff,dtype='f').ravel())
   source=g.data.shape_keys
   assert source and name in source.key_blocks
   drv=q.driver_add('value').driver;drv.type='AVERAGE'
   v=drv.variables.new();v.type='SINGLE_PROP'
   v.targets[0].id_type='KEY';v.targets[0].id=source
   v.targets[0].data_path=source.key_blocks[name].path_from_id('value')
  change(bpy.data.objects['Verge | oat grass | '+label],o)
def terrain(x,y):
 a=np.abs(x)
 return .004+np.clip((y-7.467)/2.185,.0,1.)*(np.clip((a-1.911)/2.26,0.,1.)**.764*(.077+.562*np.clip((y-10.15)/4.813,0.,1.))+np.clip((a-2.224)*2.,0.,1.)*(.039*np.sin(x*4.107+y*.286)+.021*np.sin(x*.433-y*5.49)+.019*np.sin(x*7.91+y*4.913)+.016*np.cos(14.51*x+8.611*y)))
def readv(data):
 a=np.empty((len(data),3),'f')
 data.foreach_get('co',a.ravel())
 return a
def push(data,out):data.foreach_set('co',np.ascontiguousarray(out,'f').ravel())
def mow(o):
 # Long grass sprouts from a shorter mat, with low flat gaps at the
 # service path. Apply exactly the same world map to the gust keys.
 assert np.max(np.abs(np.asarray(o.matrix_world)-np.eye(4)))<1.e-5
 oat=o.name.startswith('Verge')
 blocks=o.data.shape_keys.key_blocks
 basis=readv(blocks[0].data).reshape((-1,5,3))
 center=(basis[:,0]+basis[:,1])*.5
 x,y,z=center.T
 floor=np.maximum(-.17,np.minimum(z,terrain(x,y)-.017))
 side=o.name.endswith('north')
 flow=.059*np.sin(3.213*x-2.58*y)+.046*np.cos(x*6.42+1.896*y)+.062*np.sin(x*.911-y*3.43)
 f=.592+flow if oat else .838+flow
 if side:
  f-=.18*np.clip((x-2.997)*.714,0.,1.) if oat else .032
 else:
  f+=.061*np.sin(y*.941-11.31)
  f-=.1*np.clip((np.abs(x)-2.91)*.8,0.,1.)
 f=f.clip(.22,1.105)
 dx=.627*np.sin(x*1.923-y*.747)+.334*np.sin(y*4.78)+.171*np.cos(4.814*x)
 for key in blocks:
  a=readv(key.data).reshape((-1,5,3))
  ht=(a[:,:,2]-floor[:,None]).clip(0.,3.)
  k=np.minimum(1.,(ht/.486)**.71)
  a[:,:,2]=a[:,:,2]+ht*(f[:,None]-1.)
  a[:,:,0]+=ht*dx[:,None]*.391*k
  # The tallest blades have more weight and split apart as they droop.
  if oat:
   i=np.arange(len(center))
   a[:,:,1]+=ht*np.sin((i*1.0417)[:,None])*.193*k
   a[:,:,0]+=ht*np.cos((i*1.9239)[:,None])*.172*k
  push(key.data,a)
 push(o.data.vertices,readv(blocks[0].data))
 o.data.update()
def wind(o,source,power):
 a=readv(o.data.vertices)
 x,y,z=a.T
 side=1. if 'north' in o.name else -1.
 dist=np.sqrt((x+.297)**2+(y-10.982)**2)
 shell=np.clip((dist-4.31)/2.211,.0,1.)
 above=np.maximum(.0,z-terrain(x,y))
 gust=(above**1.36*power)[:,None]
 radial=np.stack([(x+.297)/np.maximum(.1,dist),(y-10.982)/np.maximum(.1,dist),-np.full_like(x,.386)],1)
 o.shape_key_add(name='Still',from_mix=False)
 for name,move in [('Blast | near verge',radial*(1-shell)[:,None]),('Blast | outer bank',radial*shell[:,None]),('Lee / breathing',np.array([-.233,.047,-.026]))]:
  q=o.shape_key_add(name=name,from_mix=False)
  q.slider_min=-1.;q.slider_max=1.42
  push(q.data,a+move*gust)
  driver=q.driver_add('value').driver;driver.type='AVERAGE'
  v=driver.variables.new();v.type='SINGLE_PROP'
  v.targets[0].id_type='KEY';v.targets[0].id=source
  v.targets[0].data_path=source.key_blocks[name].path_from_id('value')
def sod(col,side):
 # Low clumps on both shoulders of the passage. Blade size is in metres
 # and is independent of the camera. Cross-veins give a warm second tone.
 label='north' if side>0 else 'south'
 g=bpy.data.objects['Grass | '+label]
 r=np.random.default_rng(804+side);u=r.uniform
 n=6487
 cx=(1.695+u(0.,1.,n)**1.315*6.2)*side
 cy=u(7.65 if side<0 else 8.46,15.53,n)
 phase=np.sin(cx*.961+cy*2.111)
 yedge=cy-(9.601+.35*phase if side>0 else 7.49+.209*phase)
 off=np.clip((np.abs(cx)-1.742)*3.,0.,1.)*np.clip(yedge*2.11,0.,1.)
 grade=.219*np.sin(5.47*cy-.669*cx)+.273*np.cos(4.831*cx+1.521*cy)+.212*np.sin(1.211*cx+.891*cy)
 h=(.147+.097*grade+.36*u(0.,1.,n)**2.53)*off+.031
 h*=np.where((np.abs(cx)<2.806)&(cy<11.19),.43,.97)
 age=np.clip(2.33+2.73*grade+.847*phase+u(.0,2.93,n)+2.42*np.exp(-.673*(np.abs(cx)-2.46)**2),0.,8.)
 nbl=6;m=n*nbl
 def dup(z):return np.repeat(z,nbl)
 x=dup(cx)+u(-.124,.125,m)
 y=dup(cy)+u(-.128,.123,m)
 z=terrain(x,y)-.029-.05*np.clip(-dup(yedge)*3.,0.,1.)
 base=np.stack((x,y,z),1)
 dim=dup(h)*u(.48,1.24,m)
 ang=u(0.,math.tau,m)
 curve=dim*u(.31,1.21,m)
 drift=np.stack([curve*np.cos(ang)+dim*.32*np.cos(dup(cx)+y),curve*np.sin(ang),dim*(1.-.293*(curve/dim)**2)],1)
 across=np.stack([-np.sin(ang),np.cos(ang),u(-.87,.82,m)],1)*u(.0073,.0237,m)[:,None]
 mid=base+drift*.512
 mid[:,2]+=dim*.28
 end=base+drift
 end[:,2]-=dim*.164
 vertices=np.stack((base-.41*across,base+.41*across,mid-across,mid+across,end),axis=1).reshape(-1,3)
 faces=np.arange(m)[:,None,None]*5+np.array([[0,1,3],[0,3,2],[2,3,4]])
 me=bpy.data.meshes.new('Ditch grass | '+label)
 me.from_pydata(vertices.tolist(),[],faces.reshape(-1,3).tolist())
 for material in g.data.materials:me.materials.append(material)
 ind=np.clip(dup(age)+u(-1.44,1.82,m),0.,8.).astype('i')
 me.polygons.foreach_set('material_index',np.repeat(ind,3))
 me.update()
 o=bpy.data.objects.new(me.name,me);col.objects.link(o)
 wind(o,g.data.shape_keys,.667)
 change(bpy.data.objects['Ditch grass | '+label],o)
def brambles(col):
 A=getpoint()
 seed=random.Random(6438)
 u=seed.uniform
 for label,knots in [('north',[(331,233,13.13,.713),(342,227,13.711,.791),(350,228,13.24,.583),(368,236,13.54,.621),(325,244,12.651,.411),(400,238,15.191,.416),(303,251,15.561,.328)]),('south',[(144,228,14.72,.371),(155,220,14.23,.469),(165,224,14.125,.391),(171,239,14.84,.344),(109,232,14.291,.372)])]:
  g=bpy.data.objects['Grass | '+label]
  bush=Bunch()
  for x,y,z,h in knots:
   tip=A(x,y+(8.15 if label=='north'else 6.25),z)
   p=V((tip.x,z,float(terrain(tip.x,z))-.012))
   for j in range(63):
    phi=j*2.399963+u(-.17,.19)
    reach=h*u(.138,1.23)
    root=p+V((math.cos(phi)*.108,math.sin(phi)*.132,-.023))
    branch=tip+V((math.cos(phi)*reach,math.sin(phi)*reach,-reach*.294+h*u(-.562,.224)))
    knee=root.lerp(branch,.587)+V((u(-.172,.16),u(-.172,.16),.046))
    bush.pole(root,knee,.014,.007,0)
    bush.pole(knee,branch,.009,.001,0)
    age=seed.choice([2,3,4,4,5])if label=='north'else seed.choice([1,2,2,3,4])
    for child in range(5):
     a=phi+2.837*child
     off=V((math.cos(a)*.211,math.sin(a)*.191,u(-.09,.156)))
     end=branch+off
     base=knee.lerp(branch,u(.19,.876))
     bush.pole(base,end,.004,.001,0)
     for i in range(9):
      angle=a+i*2.399
      d=u(.057,.147)
      leaf=V((math.cos(angle),math.sin(angle),u(-.468,.781)))*d
      w=V((-math.sin(angle),math.cos(angle),u(-.876,.668)))*d*u(.19,.467)
      loc=base.lerp(end,u(.294,1.119))
      bush.sprout(loc,leaf,w,V((d*.014,d*.052,d*.143)),min(8,age+seed.choice([-1,0,0,0,1,2])))
  o=bush.finish('Creeping brambles | '+label,col,g.data.materials)
  wind(o,g.data.shape_keys,.204)
  change(bpy.data.objects['Creeping brambles | '+label],o)
def grow(which):
 name={'plant':'03-Batching-Plant','portal':'04-West-Portal'}[which]
 src=D/(name+'.blend')
 folder=D/'grown'
 folder.mkdir(exist_ok=True)
 out=folder/(name+'-Full.blend')
 if out.exists():
  raise FileExistsError('Move the previous full version before generating again: '+str(out))
 bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False)
 sc=bpy.context.scene
 sc.frame_set(1)
 shrubs(which=='plant')
 if which=='portal':
  growth14()
  col=next(c for c in bpy.data.collections if c.name.startswith('11K'))
  reeds(col)
  for o in list(sc.objects):
   if o.name.startswith(('Grass | ','Verge | oat grass | ')):mow(o)
  col=next(c for c in bpy.data.collections if c.name.startswith('11L'))
  sod(col,-1);sod(col,1);brambles(col)
  for frame in (1,24,61,74):
   sc.frame_set(frame)
   for obj in sc.objects:
    if obj.type=='MESH'and obj.data.shape_keys and not obj.name.startswith('Grass | '):
     master=bpy.data.objects['Grass | '+obj.name.split(' | ')[-1]].data.shape_keys
     for q in list(obj.data.shape_keys.key_blocks)[1:]:
      assert abs(q.value-master.key_blocks[q.name].value)<.0001
 sc.frame_set(1)
 bpy.data.orphans_purge(do_recursive=True)
 sc['vegetation']='Full foliage'
 bpy.context.view_layer.update()
 bpy.context.preferences.filepaths.save_version=0
 bpy.ops.wm.save_as_mainfile(filepath=str(out),relative_remap=False,compress=True,check_existing=False)
 print('GROWN',out,sum(len(o.data.vertices) for o in sc.objects if o.type=='MESH'))
if __name__=='__main__':
 args=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else []
 for item in args or ['plant','portal']:
  if item not in ('plant','portal'):raise ValueError('Expected plant or portal')
  grow(item)
