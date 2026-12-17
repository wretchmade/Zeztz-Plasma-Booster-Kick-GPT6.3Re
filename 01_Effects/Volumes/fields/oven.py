"""48 Hz moving gas fields, using the IK-corrected Blender transforms.
A frame number is an exposure number starting at 1. VDB assets stay separate
from the native 24-Hz preview cache. The fields are integrated with Cycles.
"""
import os,sys,time,json,math,ctypes
from pathlib import Path
D=Path(__file__).resolve().parent

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import pressure as p
import spectral as g
import numpy as np
from scipy.spatial.transform import Rotation
# Inclusive limits of each volume object's original lifetime.
fx={'ignition':(14,253,.00691),'charge':(108,217,.00985),'impact':(2,50,.00882),'ascent':(38,61,.00452),'seven':(1,213,.0196)}
NAT=p.Pressure;GAS=g.Gas
from nozzle48 import adapt
class Field(NAT):
 def jet(self,origin,vector,radius,flux,speed,now,seed,color=.0,bend=0.,turb=1.,dense=.23,mush=0.,phase=0.,sleeve=False):
  i=Field.tick
  origin,vector,radius,flux,color,bend,turb,dense,mush=adapt(i,origin,vector,radius,flux,seed,color,bend,turb,dense,mush,sleeve)
  L=np.linalg.norm(vector)
  # The hand jets are sheeted outside and pinch to a short incandescent
  # core, especially in the cobalt phase. Keep the footer vortices warm.
  arm=1. if abs(seed-1.124)<.001 or abs(seed-3.388)<.001 else .0
  boot=1. if 5.39<=seed<=7.02 and L>.33 else .0
  if L>.51 and not sleeve:
   phase2=p.control(i,[(480,0.),(508,.24),(523,.76),(544,1.),(557,.61),(590,.78),(623,1.),(642,.87),(654,.75),(663,.92),(677,.53),(699,0.)])
   hot=p.control(i,[(482,.1),(502,.43),(512,.89),(534,1.),(543,.26),(561,.05),(626,.05),(645,.34),(656,.97),(669,.28),(681,.1)])
   thin=phase2*(.049+.147*arm+.031*boot)
   if color>0 or arm or boot:
    radius*=1.-thin
    flux*=(1.-.13*phase2*arm)*(1.+.124*hot)
    turb*=1.+.093*phase2
   bend+=.014*math.sin(seed*8.344+now*7.63)*phase2
   if arm:
    # Convection carries two fine filaments along the exposed side.
    a=np.array(origin);v=np.array(vector)
    sign=-1. if seed<3. else 1.
    n=p.unit(np.cross(v,[0.,1.,0.]))
    if n[0]*sign<0.:n*=-1.
    for j in (-1,1):
     w=v*(.859+.042*j+.058*math.sin(seed*5.+now*13.))+n*radius*(j*.824-.09)
     cor=max(0.,min(1.,color+.257*phase2))
     super().jet(a+n*radius*j*.194,w,.258*radius,.428*flux*phase2,speed*1.132,now,35.+seed+j,
       cor,bend+j*.038,1.41*turb,.08,.253,phase)
  if boot and seed<6. and not sleeve and 509.<i<556.:
   # Two staggered, darker tongues outside the ankle flare. The outer
   # shear layer follows the ground instead of lining up with the core.
   reach=p.control(i,[(509.,0.),(517.,.31),(523.,.69),(528.,.984),(533.,1.),(538.,.807),(544.,.474),(551.,.19),(556.,0.)])
   a=np.asarray(origin);v=np.asarray(vector)
   for k,offset in enumerate(([-.091,.047,.053],[.022,-.067,-.033])):
    jet=v*np.array([1.138+.13*k,1.08,.81-.101*k])
    jet+=np.array([-.109,.032,-.019])*reach
    super().jet(a+offset,jet,radius*(.617-.091*k),.459*flux*reach,speed*(.914-.08*k),now+.023*k,47.13+k,.0,.054-.026*k,1.337*turb,.257,.184,phase)
   a=a+v*.835
   super().puff(a+[-.067,.018,.043],[.184,.153,.133],reach*.413,now*1.81,24.2)
  if arm:
   # Rolling flame caps. A slower head of gas curls out of the core at
   # the visible standoff point, before the same arm sweeps horizontally.
   cap=p.control(i,[(627.,0.),(637.,.022),(640.,.591),(645.,.902),(649.,.17),(653.,.0)]) if seed<3. else p.control(i,[(648.,0.),(651.,.18),(653.,.651),(655.,1.),(657.,.793),(659.,.21),(661.,0.)])
   if cap>.013:
    a=np.asarray(origin);v=np.asarray(vector)
    super().jet(a+v*.684,v*.314,radius*(1.14+.153*cap),.647*flux*cap,1.383,now,173.+seed,max(.0,color*.563),.014,.617*turb,.109*cap,.34,phase*.37)
   if 648.<i<681.:
    star=p.control(i,[(648.,.0),(655.,.159),(663.,.81),(669.,.959),(674.,.86),(681.,.0)])
    v=p.unit(np.asarray(vector))
    super().jet(np.array(origin)-v*.019,v*.243,radius*1.15,flux*.671*star,2.17,now,113.+seed,color*.37,.015,1.173*turb,.039,.429,.28)
  return super().jet(origin,vector,radius,flux,speed,now,seed,color,bend,turb,dense,mush,phase,sleeve)
class Chromatic(GAS):
 def ray(self,base,vector,radius,gain,now,seed,phase,spread=.0,bend=.0,blur=.0,turb=1.,speed=2.1,
          film=.8,white=.01,decay=.5,curve=g.prismatic,flatten=.86,density=.114):
  i=Chromatic.tick;tag=Chromatic.tag
  if tag=='charge':
   if 1146<=i<1196 and 179.<=seed<215.:
    radius*=.852
    gain*=.896
    white*=.286
    # Move the individual red and blue edge layers off the shared axis.
    s=-1 if seed<195. else 1
    z=.034 if .44<phase<.87 else -.029
    base=base+np.array([s*(.017 if z>0 else -.022),-.013,z])
   if 1180.<i<1245.:
    white*=.64
    if radius>.22 and i>=1203.:gain*=.79
    if radius>.16 and i>=1212.:turb*=1.083
  if tag=='impact'and i>1504.:
   gain*=.946 if seed>23 else 1.051
   white*=.78
  if tag=='ascent':
   if .387<phase%1.<.83:gain*=1.282
   white*=.782
  if tag=='seven'and 1649.<i<1712.:
   white*=.811
   density*=1.123
  return super().ray(base,vector,radius,gain,now,seed,phase,spread,bend,blur,turb,speed,film,white,decay,curve,flatten,density)
def addition(a,row):
 i=row['source'];t=(i-1178.)/24.;m=g.screen_coords(row,'boost',42.57)
 strength=p.control(i,[(1146,0),(1152,.17),(1158,.61),(1163,.88),(1167,.69),(1173,.36),(1182,.09),(1187,0.)])
 if strength>.003:
  for sign,limb in [(-1.,'R'),(1.,'L')]:
   wrist=m['Palm.'+limb];elbow=m['Cuff.'+limb]
   pos=wrist*.31+elbow*.69
   for j,(hue,dl)in enumerate([(.738,.089),(.294,.011),(.012,-.041)]):
    o=pos+np.array([sign*(.029-.017*j),-.172,dl])
    v=np.array([sign*(.113+.017*j),-.034,.171-.107*j])
    a.ray(o,v,.052+.014*(j==0),strength*(.58+.214*(j==0)),t,706.+j*3.237+sign,hue,.037,bend=.025*sign,
     blur=.266,turb=1.52,speed=2.6,film=.912,white=.004,decay=.772,density=.047)
 roll=p.control(i,[(1203,.0),(1210,.242),(1216,.81),(1222,.977),(1229,.83),(1234,.71),(1242,.469),(1247,.044),(1250,0.)])
 if roll>.003:
  for j,s in enumerate([-1.,1.]):
   shoulder=m['Upper.'+('L' if j else 'R')]
   # A diffuse blue back layer expands independently of the red stream.
   for n in range(3):
    h=math.sin(1.83*t+5.24*n+s)
    pos=shoulder+np.array([s*(.05+.112*n),.171,.03+.102*n])
    vec=np.array([s*(.77+.363*n+.209*h),.291,.56+.304*n+.184*h])
    a.ray(pos,vec,.19+.09*n,roll*(.316-.048*n),t,576.+n+8.3*s,.65+.051*n,.039,
          .158*s,.324,1.816,3.61,.823,.009,.534,g.cerulean,.871,.147)
   a.ray(shoulder+[s*.11,.063,.047],[s*.96,.041,-.39],.146,roll*.425,t,145.71+j,.145,.14,
        .081*s,.211,1.62,3.08,.791,.032,.853,g.prismatic,.776,.047)
cache_root=D.parent/'generated'
def cache(tk,f):return cache_root/'dynamics48'/tk/(tk+'_%04d.vdb'%f)

def expose(tag,t,r,dx):
 p.frame_path=cache
 p.Pressure=Field
 g.Gas=Chromatic
 Field.tick=Chromatic.tick=r['source']
 Chromatic.tag=tag
 if tag=='ignition':
  # Each costume has an inactive set of controls outside its live range.
  # Drive the hot tips by the actor on camera during the handover.
  if t<139:
   a=r['cast']['bolt'];b=r['cast']['boost']
   u=float(p.smooth(122.,136.,t))
   for k,val in a['world'].items():
    if k in b['world']:b['world'][k]=((1.-u)*np.array(val)+u*np.array(b['world'][k])).tolist()
  vol=p.ignition_frame((t+1)*.5,r,dx)
 else:
  vol=getattr(g,tag+'_frame')((t+1)*.5,r,dx)
  if tag=='charge':addition(vol,r)
 size=vol.save(tag,t)
 return size
