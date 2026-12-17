"""Pressure and direction of the shoulder-roll exhaust, in prop coordinates.
Control times below are local to shot 04 on the 24 Hz performance clock.
Every evaluation is performed on the actual 48 Hz volume.
"""
import numpy as np
def ease(t,a,b):
 v=max(0.,min(1.,(t-a)/(b-a)))
 return v*v*(3.-2.*v)
def lerp(t,pairs):
 for a,b in zip(pairs,pairs[1:]):
  if t<=b[0]:
   return a[1]+(b[1]-a[1])*ease(t,a[0],b[0])
 return pairs[-1][1]
def adapt(i,origin,vector,radius,flux,seed,color,bend,turb,density,mush,sleeve):
 t=i-463.
 if 164.<t<237. and not sleeve:
  b=round(seed,3)
  a=np.array(origin,dtype='d')
  v=np.array(vector,dtype='d')
  if b in (1.124,2.936,8.955,11.847,8.723,3.388,3.936,9.955,14.037,9.723):
   second=b in (3.388,3.936,9.955,14.037,9.723)
   main=b in (1.124,3.388)
   pin=b in (8.955,9.955)
   sheath=b in (8.723,9.723)
   sign=1. if second else -1.
   # Each fan has a different combustion length during the roll. As
   # the right wrist turns, its white core and jacket die off in air
   # before the second, horizontal, impulse opens both jets up again.
   weight=ease(t,165.,181.)*ease(t,221.,204.)
   side=ease(t,181.,191.)*ease(t,208.,199.)
   level=ease(t,193.,205.)*ease(t,235.,216.)
   skew=ease(t,185.,192.)*ease(t,202.,194.)
   if second:
    length=lerp(t,[(164,1.),(177,.968),(182,.875),(186,.769),(189,.624),(190,.561),(192,.524),(194,.562),(198,.746),(205,.937),(217,1.)])
    v[0]*=1.-.089*side-.076*skew
    v[2]*=1.+.088*skew+.052*side+.066*ease(t,194.,198.)*ease(t,204.,201.)
    if not pin:
     v*=length
    if main or not (pin or sheath):
     color=color*(1.-.71*skew)
    a[0]-=.026*skew
    a[2]+=.029*side
   else:
    v[0]*=1.+.097*weight+.071*side
    v[2]*=1.-.066*side
    if not pin:v*=lerp(t,[(164,1.),(174,.896),(179,.728),(182,.696),(185,.863),(190,1.),(199,1.)])
    color+=.192*side*(1.-color)
    a[0]-=.021*skew
    a[2]+=.009*side
   if not pin:
    # Tip down the leading wrist in the follow-through. Retain the
    # offset between the two axes after the forward sweep.
    v[2]-=(.086+.054*ease(t,193.,200.)*ease(t,211.,205.) if second else .254)*np.linalg.norm(v)*level
    a[2]+=(.047 if second else .019)*level
    radius*=1.-.131*weight-.082*level+.117*skew*second+.175*level*(not second)
    # A band of the left gauntlet stays violet across the direction change.
    if not second:color+=.247*ease(t,179.,189.)*ease(t,207.,202.)*(1.-color)
    if second:color*=1.-.64*ease(t,186.,191.)*ease(t,203.,197.)
    flux*=1.+.134*weight+.069*side-.064*level+.118*(not second)*level
    turb*=1.-.123*side
   if sheath:flux*=1.-.473*side
   if main:
    dense_gain=.997+.129*weight
    density*=dense_gain
    mush=max(.045,mush-.088*side)
    bend-=.023*sign*skew
  elif b in (5.42,6.96):
   carry=ease(t,164.,185.)*ease(t,200.,194.)
   v[2]*=1.-(.137 if b==6.96 else .055)*carry
   radius*=1.-.18*carry
   flux*=1.-.35*carry
  elif b in (15.,16.,18.489):
   late=b!=15.
   lag=ease(t,197.,205.)*ease(t,218.,208.)
   linger=ease(t,197.,209.)*ease(t,236.,226.)
   # Two separate exhaust pulses reach the floor at different times.
   # The screen-right column rises after the left-hand tongue.
   v*=1.-(.259 if late else .057)*lag
   v[0]*=1.+(.146 if late else .038)*lag
   radius*=1.-.142*lag+.082*linger
   flux*=1.-.174*linger
   density*=1.+.134*linger
   turb*=1.-.107*linger
  origin,vector=a,v
 if 39.<t<163. and not sleeve:
  b=round(seed,3)
  if b in (1.124,2.936,8.955,11.847,8.723,3.388,3.936,9.955,14.037,9.723):
   second=b in (3.388,3.936,9.955,14.037,9.723)
   bank=ease(t,47.,56.)*ease(t,93.,80.)
   line=ease(t,82.,97.)*ease(t,120.,102.)
   sweep=ease(t,93.,111.)*ease(t,163.,143.)
   flare=ease(t,58.,70.)*ease(t,90.,83.)
   v=np.array(vector,dtype='d')
   if second:
    v[0]*=1.-.047*bank+.109*line-.016*sweep
    v[2]*=1.+.081*line-.031*sweep
   else:
    v[0]*=1.-.091*bank+.063*sweep
    v[2]*=1.-.11*bank+.064*line
   vector=v
   radius*=1.-.121*bank-.127*sweep
   flux*=1.-.142*flare-.159*sweep
   if t>80.:color+=.056*sweep*(1.-color)
   turb*=1.-.177*sweep
 # Two different nozzles track the wrist through the pull back. The
 # handover crosses a narrow stationary column on the right of the body.
 b=round(seed,3)
 if not sleeve and b in (1.124,2.936,8.955,11.847,8.723,3.388,3.936,9.955,14.037,9.723):
  second=b in (3.388,3.936,9.955,14.037,9.723)
  core=b in (1.124,3.388)
  a=np.array(origin,dtype='d');v=np.array(vector,dtype='d')
  jump=ease(t,37.,41.)*ease(t,53.,47.)
  bank=ease(t,49.,57.)*ease(t,68.,61.)
  rise=ease(t,56.,64.)*ease(t,96.,82.)
  stretch=ease(t,76.,87.)*ease(t,134.,111.)
  up=ease(t,135.,152.)*ease(t,184.,168.)
  if second:
   v[0]*=1.+.14*jump+.184*bank+.059*stretch
   v[2]*=1.-.167*jump-.095*bank-.134*rise-.031*stretch
   a[0]-=.019*jump+.043*rise
   a[2]-=.043*stretch
   radius*=1.-.101*jump-.053*rise+.082*stretch+.075*up
   flux*=1.+.301*bank+.178*up
  else:
   # The inner exhaust tilts outwards just as the active suit changes.
   # Scale transverse deflection with the current core length, to keep
   # the pin, sheath and narrow white core coaxial.
   v[0]-=abs(v[2])*(.01*jump+.153*bank+.152*rise+.056*stretch)
   v[2]*=1.+.093*jump-.096*rise-.188*stretch
   a[0]+=.029*bank+.045*rise+.016*stretch
   a[2]-=.037*rise+.032*stretch
   radius*=1.-.212*jump+.178*rise+.104*stretch-.048*up
   flux*=1.+.346*rise+.058*stretch-.087*up
  if core:
   # Tight, hotter band remaining behind the cold outer edges.
   color=max(color,.286*rise+.193*up)
   turb*=1.-.209*rise-.113*up
   mush*=1.-.237*rise
  sleevefall=ease(t,189.,198.)*ease(t,228.,218.)
  tilt=ease(t,195.,204.)*ease(t,219.,213.)
  if second:
   a[0]-=.045*sleevefall
   a[1]+=.061*sleevefall
   a[2]-=.033*sleevefall
   v[2]*=1.-.113*tilt
   v*=1.-.198*sleevefall
   radius*=1.-.119*tilt
   dense_trim=.083
  else:
   a[0]+=.049*sleevefall
   a[1]+=.051*sleevefall
   a[2]+=.011*sleevefall
   v[2]*=1.-.075*tilt
   v*=1.-.189*sleevefall
   radius*=1.-.135*tilt
   dense_trim=.062
  density*=1.-dense_trim*tilt
  origin,vector=a,v
 if not sleeve and b in (5.42,6.96):
  # The ground recirculation separates from the sleeve flow. Leave the
  # top half of the re-forming torso dark for the short hand-off.
  a=np.array(origin,dtype='d');v=np.array(vector,dtype='d')
  left=b==5.42
  pop=ease(t,25.,31.)*ease(t,43.,39.)
  back=ease(t,43.,53.)*ease(t,86.,71.)
  shed=ease(t,50.,61.)*ease(t,80.,67.)
  haze=ease(t,66.,75.)*ease(t,110.,97.)
  pump=ease(t,80.,94.)*ease(t,131.,112.)
  if left:
   v[0]-=abs(v[2])*(.207*pop+.153*back+.468*shed+.153*haze)
   v[2]*=1.-.209*pop-.182*haze-.076*back
   a[0]+=.082*shed+.037*haze
   a[2]+=.108*shed+.054*haze
   radius*=1.-.079*back-.183*shed-.234*haze-.048*pump
   flux*=1.+.168*pop+.159*back-.257*haze-.084*pump
   color*=1.-.282*shed
   turb*=1.-.074*shed
  else:
   v[0]*=1.+.12*pop-.089*back
   v[2]*=1.-.238*pop+.143*back-.084*haze
   a[0]-=.056*shed
   a[2]+=.086*shed+.053*pump
   radius*=1.-.191*shed-.133*haze-.072*pump
   flux*=1.+.043*pop-.189*back-.139*haze-.158*pump
  origin,vector=a,v
 if not sleeve and b in (15.,16.,18.489):
  # The red fronts rise from outside the field. They reach the upper
  # corners in different exposures as the camera rises.
  w=ease(t,197.,204.)*ease(t,227.,218.)
  v=np.asarray(vector,dtype='d').copy()
  v[0]*=1.-(.26 if b==15. else .101)*w
  v[2]*=1.-(.077 if b==15. else .109)*w
  radius*=1.-.058*w
  flux*=1.+.096*w
  vector=v
 # Ignition starts under the shin guard. The spent film on the instep
 # is drawn outwards and up only as the front clears the raised arms.
 if t<62.25:
  burst=ease(t,23.,30.)*ease(t,50.,42.)
  alpha=ease(t,26.,32.)*ease(t,48.,39.)
  turn=ease(t,36.,42.)*ease(t,52.,47.)
  pit=ease(t,42.,49.)*ease(t,62.,56.)
  if b in (5.42,6.96) and not sleeve:
   a=np.asarray(origin,dtype='d').copy()
   v=np.asarray(vector,dtype='d').copy()
   s=1. if b>6. else -1.
   bias=ease(t,29.,32.)*ease(t,38.,34.)
   if s>0.:
    # Wide boot on the far side goes out momentarily behind the shin.
    v[0]-=.112*alpha+.094*turn
    v[2]*=1.0-.264*alpha-.096*turn
    a[2]+=.073*alpha
    a[0]-=.03*turn
    flux*=1.+.126*bias-.199*turn
    radius*=1.+.098*bias-.088*turn
   else:
    # The near flame follows the lower left edge of the raised shin.
    a[0]-=.061*alpha
    a[1]-=.048*alpha
    v[0]-=.043*alpha
    v[2]*=1.-.133*turn
    radius*=1.-.218*alpha-.076*turn
    flux*=1.-.239*bias-.199*turn
   v[0]-=s*.206*pit
   v[2]*=1.-.064*pit
   a[2]+=.081*pit
   turb*=1.-.237*alpha+.115*pit
   density*=1.+.308*alpha
   mush*=1.-.221*alpha
   vector,origin=v,a
  elif b in (1.124,2.936,8.955,11.847,8.723,3.388,3.936,9.955,14.037,9.723,31.997) and not sleeve:
   a=np.asarray(origin,dtype='d').copy()
   v=np.asarray(vector,dtype='d').copy()
   right=b in (1.124,2.936,8.955,11.847,8.723)
   if right:
    v[0]+=.069*turn-.093*pit
    v[2]*=1.-.065*turn+.117*pit
    radius*=1.-.128*alpha-.143*turn
    flux*=1.-.259*burst-.169*turn
    a[0]-=.032*turn
   else:
    v[0]*=1.+.059*turn-.021*pit
    v[2]*=1.-.082*turn+.057*pit
    radius*=1.-.118*alpha-.052*turn
    flux*=1.-.113*burst
   a[1]-=.037*turn
   vector,origin=v,a
  elif sleeve and 4.29<b<6.49:
   flux*=1.-.573*ease(t,16.3,18.3)*ease(t,22.,19.55)+.261*alpha
   radius*=1.-.072*alpha-.069*turn
 # Withdraw the right foot as the wrist jet crosses the shin, then
 # recover the two supports. The clockwise nozzle roll is local to the
 # arm. Scale with the live axis length so the three layers stay coaxial.
 u=t-1.
 if 51.<u<103. and not sleeve:
  a=np.array(origin,dtype='d')
  v=np.array(vector,dtype='d')
  tip=ease(u,51.1,54.7)*ease(u,62.,58.)
  cloud=ease(u,52.,59.)*ease(u,88.,76.)
  sustain=ease(u,59.,67.)*ease(u,102.,89.)
  hot=ease(u,54.,59.)*ease(u,79.,72.)
  cros=ease(u,66.,76.)*ease(u,101.,90.)
  if b in (1.124,2.936,8.955,11.847,8.723):
   pitch=lerp(u,[(51.,0.),(53.,.172),(55.89,.359),(58.,.331),(60.4,.195),
     (63.,.074),(66.1,.027),(70.,.072),(74.,.041),(77.,.063),(81.,.101),
     (89.,.051),(97.5,.072),(102.,0.)])
   v[0]+=(pitch+.018*cloud+.012*cros)*abs(v[2])
   v[2]*=1.-.096*tip+.044*cros
   a[0]+=.009*tip+.008*cloud+.009*cros
   a[1]-=.036*tip
   radius*=1.-.156*tip-.136*hot+.079*cros
   flux*=1.-.211*cloud+.055*cros
   turb*=1.-.117*tip
   if b==1.124:
    color+=.146*hot*(1.-color)
    bend+=.023*tip
  elif b in (3.388,3.936,9.955,14.037,9.723):
   v[0]-=abs(v[2])*(.169*tip+.102*cloud+.057*sustain)
   a[0]-=.021*tip+.018*sustain
   v[2]*=1.+.079*tip+.066*cloud
   radius*=1.-.079*cloud-.087*cros
   flux*=1.-.159*cloud+.054*cros
   turb*=1.-.083*cloud
   if b==3.388:color+=.096*hot*(1.-color)
  elif b==5.42:
   # The near ankle has become the rear ankle. Redirect the shear fan
   # away from the planted foot and preserve the hot root at the sole.
   v[0]-=.161*hot+.142*cros
   v[2]*=1.-.189*hot+.053*cros
   a[0]-=.045*cloud+.018*sustain
   a[2]-=.036*cloud
   radius*=1.+.101*hot+.128*sustain
   flux*=1.+.175*hot+.31*sustain
   turb*=1.-.169*hot
   density*=1.+.174*cros
  elif b==6.96:
   v[0]-=.038*hot
   v[2]*=1.-.06*cloud
   a[2]-=.041*hot
   radius*=1.-.041*cloud+.091*sustain
   flux*=1.+.139*hot+.017*cros
  origin,vector=a,v
 return origin,vector,radius,flux,color,bend,turb,density,mush
