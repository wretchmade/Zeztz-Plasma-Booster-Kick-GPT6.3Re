"""Sparse moving gas fields. Emitter trajectories are read from the measured 3-D rig, never from pictures.
The pressure clock and colour fronts are independent. Voxels in the efflux frame advect past a
multi-scale curl field. This is a directed plume model, not a Navier-Stokes simulation.
"""
from pathlib import Path
import os,sys,math,time,json,argparse
from math import pi,sin,cos,tau,exp,sqrt
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
if os.name=='nt' and len(Path(sys.executable).parents)>3:
    dll=os.add_dll_directory(str(Path(sys.executable).parents[3]))
import openvdb as vdb
ROOT=Path(__file__).resolve().parent

import numpy as np

from scipy.ndimage import gaussian_filter,map_coordinates
r=np.random.default_rng(815)
field=gaussian_filter(r.standard_normal((96,96,96),dtype=np.float32),.78,mode='wrap');field/=field.std()
def unit(v):return v/max(1e-7,np.linalg.norm(v))
def clamp(x):return np.minimum(1.,np.maximum(0.,x))
def smooth(a,b,x):
    u=clamp((x-a)/(b-a))
    return u*u*(3.-2.*u)
def clock(t,keys):
    k=np.asarray(keys)
    return [float(np.interp(t,k[:,0],x)) for x in k.T[1:]]
def control(t,keys):return clock(t,keys)[0]
def noise(x,y,z):
    return map_coordinates(field,[x,y,z],order=1,mode='grid-wrap',prefilter=False)
def frame_path(name,f):return ROOT/'dynamics'/name/(name+'_%04d.vdb'%f)
def write_grids(name,f,arrays,step,lo):
    layers=[]
    for label,data in arrays:
        g=vdb.FloatGrid();g.name=label;g.gridClass=vdb.GridClass.FOG_VOLUME;g.saveFloatAsHalf=True
        g.transform=vdb.createLinearTransform(voxelSize=step)
        g.copyFromArray(data,ijk=tuple(map(int,lo)),tolerance=.00147)
        layers.append(g)
    p=frame_path(name,f);tmp=p.with_suffix('.tmp.vdb')
    # Use a short relative name for OpenVDB builds with narrow paths.
    previous=Path.cwd()
    try:
        os.chdir(tmp.parent)
        vdb.write(tmp.name,grids=layers)
    finally:os.chdir(previous)
    tmp.replace(p)
    return round(p.stat().st_size/1048576,2)
class Pressure:
    def __init__(self,lo,hi,dx):
        self.step=dx;self.lo=np.floor(np.array(lo)/dx).astype(int)
        self.size=np.ceil(np.array(hi)/dx).astype(int)-self.lo
        self.d=np.zeros(self.size,np.float32)
        self.flame=np.zeros_like(self.d)
        self.vector=np.zeros_like(self.d)
    def box(self,lo,hi):
        a=np.clip(np.floor(np.asarray(lo)/self.step).astype(int)-self.lo,0,self.size)
        b=np.clip(np.ceil(np.asarray(hi)/self.step).astype(int)-self.lo,0,self.size)
        loc=[(np.arange(i,j,dtype=np.float32)+k)*self.step for i,j,k in zip(a,b,self.lo)]
        s=tuple(slice(i,j) for i,j in zip(a,b))
        return s,loc[0][:,None,None],loc[1][None,:,None],loc[2][None,None,:]
    def save(self,name,f):
        return write_grids(name,f,(('density',self.d),('flame',self.flame),('cobalt',self.vector)),self.step,self.lo)
    def fill(self,s,mark,soot,burn=None,blue=0.):
        d=self.d[s]
        d[mark]=np.maximum(d[mark],soot)
        if burn is not None:
            f=self.flame[s];col=self.vector[s];a=f[mark]
            col[mark]=np.where(burn>=a,blue,col[mark])
            f[mark]=np.maximum(a,burn)

    def jet(self,origin,vector,radius,flux,speed,now,seed,color=.0,bend=0.,turb=1.,dense=.23,mush=0.,phase=0.,sleeve=False):
        a=np.asarray(origin,dtype=np.float32)
        vec=np.asarray(vector,dtype=np.float32);length=float(np.linalg.norm(vec))
        if length<.043 or (flux<.019 and dense<.1) or radius<.008:return
        e=vec/length
        ux=unit(np.cross(e,[0.,1.,0.])).astype(np.float32)
        uy=unit(np.cross(e,ux)).astype(np.float32)
        pad=radius*1.842+.045+abs(bend)
        s,x,y,z=self.box(a+np.minimum(0,vec)-pad,a+np.maximum(0,vec)+pad)
        x=x-a[0];y=y-a[1];z=z-a[2]
        u=x*e[0]+y*e[1]+z*e[2]
        v=x*ux[0]+y*ux[1]+z*ux[2]
        w=x*uy[0]+y*uy[1]+z*uy[2]
        a0=clamp(u/length)
        scale=radius*(.344+.669*np.sqrt(a0)+mush*.302*a0*a0)
        if sleeve:scale=radius*(.916+.131*np.sin(pi*a0))
        v-=bend*4.*a0*(1-a0)
        mark=(u>-.066)&(u<length+.091)&(v*v+w*w<(1.94*scale+.012)**2)
        if not np.any(mark):return
        u=u[mark];v=v[mark];w=w[mark];scale=scale[mark];t=a0[mark]
        del a0
        x=(u-speed*now)*.739;y=v+.652*seed;z=w*.73+1.742*seed
        f=(1.73+1.12*mush)/max(.035,radius)
        # The interior is advected faster than the rolling shear layer. Two counter-rotating shifts.
        theta=(.837*u+.71*(speed*now))*1.327+u*3.5+seed
        q=sin(.9*seed+now*.112)
        dx=f*x*(.49+.651*mush)
        dy=f*y
        dz=f*z
        n=noise(dx,dy,dz)
        m=noise(dx*1.117,dz*1.174+7.81,dy*1.186+15.37)
        p=noise(dx*2.73+1.4*n,dy*2.774,dz*2.811-9.35)
        h=noise(dx*4.83+3.31,dz*5.8+23.3,dy*5.43+.851*m)
        g=noise(dx*10.11,dy*11.61+7.6,dz*10.9+13.3)
        sway=turb*(.43+.93*t)*(.924+.23*mush)
        v=v/scale+sway*(.312*n+.081*p+.081*np.cos(theta))
        w=w/scale+sway*(.244*m-.096*p+.081*np.sin(theta))
        r=np.sqrt(v*v+w*w)
        fine=(p*.194+h*.159+g*.112)
        # A convected layer of thin vortices survives the bright inner core.
        sheet=np.sin(r*9.11-2.87*theta+1.346*n-.782*m+1.27*np.arctan2(v,w))
        gas=1.-r+(.175*n+.235*m+fine+.068*sheet)*sway+.064*q
        gate=smooth(-.057,.031,u)*smooth(1.062,.663,t+.139*n+.096*p)
        if sleeve:gate=smooth(-.054,.047,u)*smooth(1.061,.818,t+.066*p)
        dist=clamp((gas+.087)*1.43)
        flame=clamp((gas+.127)*1.12)
        burn=flame*gate
        # Ignition and the blue fuel front travel along the plume.
        core=clamp(gas+.1*m+.1*g+.218-.363*t)*gate
        k=1.-.873*mush
        rich=smooth(1.11,.55,t+.088*n)
        frost=clamp(.776+.413*m+.563*p+.351*h+.219*g)
        peak=clamp(.71+.629*n+.619*m+.495*p+.522*h+.243*g)
        burn=clamp((.352*burn+.462*core+.163*rich*burn)*flux)*(.16+.84*frost)
        if mush>.03:
            soot=clamp((.237+n*.14+m*.13+.136*p+.09*h+.057*g+.49*gas)*1.685)
            turf=gate*soot*clamp((gas+.132)*2.21)
            burn=clamp(burn*(1.-mush)+turf*(.537+.318*gas+.151*p+.163*h+.124*g)*mush*flux*(.127+.873*peak**3.291))
        if not sleeve:
            # Stretched filaments live in the mixing layer, expressed in local
            # axial coordinates. Their downstream speed follows the efflux.
            streak=noise(dx*.321+2.741,dy*5.91+.724*m,dz*5.91+.844*n)
            thin=clamp((streak+.17*p+.386)*1.36)
            shear=gate*clamp((gas+.21)*2.35)*clamp((1.11-gas)*1.553)
            sparkle=shear*clamp((p+.45*m+.67*g-.29)*1.736)
            burn=clamp(burn*(.82+.236*thin)+.182*shear*thin**2*clamp(flux)
                 +sparkle*(.063+.251*mush)*clamp(flux)+.049*sheet*shear*clamp(flux))
        soot=dense*dist*gate*clamp(.665+.453*m+.415*p+.312*h)*clamp(1.235-.58*burn)*(.886+6.62*mush*mush)
        if not sleeve and 1.<seed<6.98:
            # A more coherent core in the annular jet. Turbulence entrains
            # eddies at the edge while the pilot stream stays collimated.
            heart=clamp((.747-r+.131*sheet+.075*n+.096*h)*2.01)*gate
            free=clamp((.851-gas)*1.73)*clamp((gas+.163)*2.11)*gate
            roll=clamp(.353+.344*n+.287*m+.328*p+.225*h+.168*g)
            strength=clamp(flux*.882)
            burn=clamp(burn*.915+strength*(.273*heart+.136*free*roll**3.18))
            soot+=.191*free*roll*strength
        if phase>0.001:
            flameflag=clamp(color+phase*(t-.349)+.12*sheet+.06*m)
        else:flameflag=color
        if np.isscalar(flameflag):hue=float(flameflag)
        else:hue=flameflag
        self.fill(s,mark,soot,burn,hue)
    def puff(self,center,radius,amount,t,tag=0.,dye=0.):
        if amount<.001:return
        a=np.asarray(center,dtype=np.float32);r=np.asarray(radius,dtype=np.float32)
        s,x,y,z=self.box(a-r*1.48,a+r*1.48)
        x=(x-a[0])/r[0];y=(y-a[1])/r[1];z=(z-a[2])/r[2]
        d=x*x+y*y+z*z
        mark=d<2.218
        if not np.any(mark):return
        ix,iy,iz=mark.nonzero()
        a=x[ix,0,0];b=y[0,iy,0];c=z[0,0,iz]
        r0=1.-np.sqrt(d[mark])
        X=a*2.253+tag*6.7;Y=b*2.43+tag*4.;Z=c*3.019-t
        n=noise(X,Y,Z);m=noise(X*2.7+3.2,Y*2.54+5.,Z*2.4+n*.78)
        j=noise(X*5.-2.1,Y*5.76+m*.386,Z*6.1+3.215)
        k=noise(X*12.114+7.,Y*13.42+2.633,Z*13.666)
        f=clamp((r0+n*.23+m*.161+j*.101+k*.067)*1.66)*smooth(-.481,.048,r0)
        f=f*amount
        heat=f*clamp(.847+n*.174+m*.162+j*.154+k*.093)*dye
        self.fill(s,mark,f,heat)
def ignition_frame(f,rec,dx):
    i=rec['source']
    now=(i-492)/24.
    slowt=(i-492)/24.-min(1.,max(0.,(i-514.)/116.))*3.405-min(1.,max(0.,(i-630.)/102.))*2.76
    angle=math.radians(-35.51);T=np.array([[cos(angle),-sin(angle),0],[sin(angle),cos(angle),0],[0,0,1]])
    actor=rec['cast']['boost']
    def p(k):return T@actor['world'][k]
    low,high=([-2.353,-1.193,.003],[2.656,.811,2.594]) if i<604 else ([-1.942,-1.073,.002],[1.986,.818,2.587])
    grid=Pressure(low,high,dx)
    for idx,(s,key) in enumerate([(-1,'.R'),(1,'.L')]):
        palm=p('Palm'+key)
        shoulder=p('Upper'+key)
        elbow=p('Cuff'+key)
        ankle=p('Boot'+key)
        knee=p('Shin'+key)
        # Four small heat shields, matching the roots of the controls.
        for j,(aa,bb) in enumerate([(palm,elbow),(ankle,knee)]):
            a=control(i,[(473+j*3,0.),(480,.34),(485,1.24),(496,1.41),(502,.936),(516,.26),(525,.0)])
            radi=.098 if j==0 else .102
            if j==1:a*=.387
            grid.jet(aa+(bb-aa)*.072,(bb-aa)*.849,radi,a*1.047,2.3,now,5.31+s+j*.151,.0,0.,.583,.16,0.,0.,True)
        flowlag=float(smooth(643,663,i))
        origin=palm+unit(palm-elbow)*(.009-.071*flowlag)+np.array([s*(.044+.023*flowlag),-.078-.016*flowlag,.004])
        if 644<=i<713:
            # The side of the sleeve glows as the nozzle changes direction.
            amount=control(i,[(643,.0),(652,.488),(661,1.097),(671,1.34),(677,1.23),(687,1.101),(700,.851),(705,.624),(713,.0)])
            v=np.array([s*.061,-.028,-.009])
            grid.jet(palm+v*.51,(elbow-palm)*.608+v,.06,amount*.636,1.45,slowt,2.93+s,.0,.009*s,1.14,.173,.124,.0,True)
        if 675<i<725:
            flare=control(i,[(675,0.),(683,.47),(690,.737),(696,1.),(702,1.267),(707,1.186),(713,1.026),(719,.526),(725,0.)])
            root=.72*palm+.28*elbow+np.array([s*.052,-.045,.011])
            grid.jet(root,(.043*s,-.035,.122),.081,flare*1.147,1.4,slowt,5.+idx,0.,.0,1.297,.31,.18)
        if 495<=i<=704:
            # Hand efflux. Deliberately different cant on either side of the actuator.
            if s<0:
                endvec=[(495,.04,-.056),(499,.083,.16),(501,.146,-.261),(504,.225,-.55),(510,.234,-.956),
                  (514,.01,-1.23),(518,-.363,-1.118),(521,-.441,-1.139),(526,.053,-1.674),
                  (531,.371,-1.924),(539,.336,-1.932),(546,.449,-1.966),(552,.581,-1.865),
                  (562,.737,-1.708),(570,.846,-1.658),(579,.936,-1.61),(588,.986,-1.563),
                  (599,.756,-1.651),(607,.611,-1.597),(614,.392,-1.577),(623,.146,-1.41),
                  (631,.192,-1.16),(639,.354,-1.08),(647,.749,-.941),(653,.858,-.761),
                  (659,1.061,-.603),(664,1.171,-.447),(670,1.229,-.302),(676,1.173,-.221),
                  (681,1.073,-.181),(686,.941,-.145),(691,.649,-.046),(696,.206,.003),(703,.052,.051)]
            else:
                endvec=[(495,.086,.106),(499,.064,.272),(501,.223,-.101),(505,.683,-.768),(511,.881,-1.353),
                  (516,.993,-1.448),(522,1.378,-1.178),(527,1.291,-1.568),(532,1.354,-2.1),
                  (541,1.389,-1.993),(550,1.376,-1.729),(561,1.49,-1.542),(570,1.511,-1.543),
                  (582,1.528,-1.471),(592,1.486,-1.603),(602,1.193,-1.679),(612,.894,-1.729),
                  (620,.755,-1.646),(630,.734,-1.362),(639,.797,-1.163),(649,.736,-.857),(657,.846,-.796),
                  (664,1.169,-.521),(670,1.147,-.274),(678,1.211,-.069),(684,1.012,.09),
                  (690,.614,.114),(694,.207,.041),(701,.083,.071)]
            xx,zz=clock(i,endvec)
            yy=control(i,[(492,.092),(505,.197),(524,.283),(567,.151),(600,-.013),(647,.151),(665,.236),(679,.187),(691,.062)])
            radius,flux,swirl=clock(i,[(495,.036,.1,.79),(503,.113,1.086,.51),(510,.168,1.082,.492),
                (518,.177,1.236,.688),(529,.182,1.021,1.164),(541,.219,1.437,1.3),
                (551,.208,1.75,1.085),(571,.217,1.869,1.09),(584,.216,1.8,1.061),(610,.19,1.788,1.086),
                (633,.152,1.857,1.01),(650,.147,1.91,.987),(659,.133,1.674,1.031),(668,.107,1.498,1.316),
                (674,.1,1.271,1.391),(681,.097,1.101,1.542),(691,.088,.819,1.591),(696,.058,.713,1.49),(704,.055,.0,1.58)])
            temp=float(smooth(538.+idx*2,562.,i))
            front=float(smooth(641.+idx*2,670.-idx*2,i))
            color=temp*(1.-front)
            close=smooth(531,559,i)*(1.-smooth(612,635,i))
            xx*=1.-close*(.248 if not idx else .164)
            radius*=1.-close*.131
            xx*=1.+.147*smooth(654,663,i)*(1.-smooth(676,698,i))
            # Anchor the outward roll at the elbow. The cold frame of the
            # ramp is lower and the left jet is shortened by perspective.
            lean=smooth(498,505,i)*(1.-smooth(512,518,i))
            if not idx:
                xx-=.149*lean
                xx-=.076*smooth(524,534,i)*(1.-smooth(554,565,i))
            lift=smooth(514,526,i)*(1.-smooth(574,592,i))
            xx*=1.-.19*lift
            zz*=1.-.139*lift
            zz-=.259*lean*idx
            pause=smooth(632,648,i)*(1.-smooth(655,668,i))
            xx*=1.-(.219 if idx==0 else .075)*pause
            zz*=1.+.186*pause
            xx*=1.+.114*smooth(667,672,i)*(1.-smooth(678,689,i))
            xx*=1.-.479*smooth(678,690,i)
            yy+=.058*lift
            # The root of the jet leaves the upper edge of the forearm.
            origin+=(elbow-palm)*(.139*lift+.078*lean+.107*pause)
            radius*=1.-.117*lift-.176*smooth(646,656,i)*(1.-smooth(673,681,i))
            flux*=1.-.162*lift
            if idx==0:
                # After the short pilot flame, the left core clears the
                # cuff, runs down the shin, then the nozzle turns inwards.
                jeton=smooth(502.3,505.1,i)*(1.-smooth(510.,515.,i))
                flux*=1.-.847*lean+.584*jeton
                zz*=1.-.531*lean
                xx*=1.-.621*lean
                zz-=jeton*(.612-.078*smooth(505.,510.,i))
                xx+=jeton*(.203-.197*smooth(505.,511.,i))
                radius*=1.-.212*lean+.259*jeton
                swirl+=.167*jeton
            else:
                reach=smooth(502.,508.,i)*(1.-smooth(514.,520.,i))
                zz*=1.-.092*lean
                xx+=.268*reach
                zz-=.046*reach
                flux*=1.-.019*lean-.171*reach
                swirl+=.128*reach
            mid=smooth(506.,521.,i)*(1.-smooth(568.,598.,i))
            xx*=1.-(.257 if idx==0 else .115)*mid
            if idx==0:xx-=.173*mid
            origin[0]-=s*.021*mid
            origin[2]+=.042*mid
            flux*=1.-.107*mid
            radius*=1.-.031*mid
            if mid>0:
                grid.jet(origin,unit(elbow-palm)*.313+np.array([.071*s,-.041,-.018]),
                     .096,.546*mid,2.87,slowt,3.18+idx,.768,.021*s,1.41,.136,.041)
            closeup=smooth(575.,593.,i)*(1.-smooth(631.,643.,i))
            flux*=1.-.095*closeup
            radius*=1.-.091*closeup
            xx*=1.-.186*closeup
            recoil=smooth(631,643,i)
            if recoil>0.:
                switch=smooth(645.,659.,i)
                tail=smooth(682.,691.,i)
                pilot=smooth(639.,651.,i)*(1.-smooth(670.,680.,i))
                radius*=1.-recoil*(.179+.173*switch)
                xx*=1.+.147*pilot
                if idx==1:zz-=.061*pilot
                flux*=1.-.861*tail
                # A thin membrane of colder fuel persists underneath the core.
                color=max(0.,color)
                # Warm-up travels up the fan, the right arm retains a
                # violet streak for the last few frames after the red switch.
                front=smooth(638.+idx,666.-idx*2.,i)
                color=(1.-front)*temp
                if idx==0:color+=.247*smooth(647.,654.,i)*(1.-smooth(662.,667.,i))
                origin[2]+=(.041-.007*idx)*switch*(1.-tail)
                origin[0]+=s*.009*switch
            if recoil:
                # Oriented roll-off towards the viewer. This releases
                # from the vane edge, never from the centre of the glove.
                origin[1]-=.072*recoil
                origin[0]-=s*.022*recoil
                origin[2]-=.057*recoil*(1.-smooth(662.,671.,i))
                if idx==0:color=min(1.,color+.159*smooth(643.,656.,i)*(1.-smooth(662.,667.,i)))
                xx*=1.-(.163 if idx==0 else .08)*smooth(642.,647.,i)*(1.-smooth(652.,659.,i))
                zz*=1.+.119*recoil*(1.-smooth(658.,665.,i))
            # The two wrist plumes open at different rates. Track the lower
            # flow separately from the nozzle so the wrist stays readable
            # through the long exposure and the hand does not light up.
            if 536.<i<670.:
                form=smooth(536.,556.,i)*(1.-smooth(568.,586.,i))
                spread=smooth(548.,571.,i)*(1.-smooth(656.,670.,i))
                arm=control(i,[(546,.12),(557,.24),(566,.39),(575,.482),(587,.573),(595,.532),(604,.406),
                     (612,.274),(621,.233),(631,.289),(638,.38),(646,.591),(654,.786),(663,1.067),(670,2.408)] if idx==0 else
                    [(546,.406),(557,.631),(566,.772),(575,.849),(587,.934),(596,.876),(604,.74),(612,.641),
                     (621,.58),(631,.604),(638,.818),(646,.849),(654,1.016),(663,1.651),(670,2.676)])
                xx+=(abs(zz)*arm-xx)*.697*spread
                spread2=smooth(538.,555.,i)*(1.-smooth(576.,603.,i))
                xx+=((.039 if not idx else .094)+.041*sin(i*.04115))*spread2
                flux*=1.+.181*spread2
                radius*=1.+.117*spread2
                drive=smooth(553.,577.,i)*(1.-smooth(647.,668.,i))
                # Angle-weighted delay in the white core.
                origin[0]-=s*(.042 if not idx else .014)*drive
                origin[2]+=(.037 if not idx else .043)*drive
                origin[0]+=s*(.013 if not idx else .023)*pause
                radius*=1.-.021*drive-.117*form+.003*pause
                flux*=1.-.072*drive+.117*form
                swirl+=.197*drive
                if idx==1:radius*=1.+.079*drive+.019*pause
                color*=1.-.279*form
                color=max(color,.949*smooth(551.,572.,i)*(1.-smooth(575.,589.,i)))
                if i>=629.:
                    cold=smooth(629.,639.,i)*(1.-smooth(652.,667.,i))
                    color=max(color,cold*(.955 if not idx else .994))
                    if idx==1:color=max(color,.921*smooth(635.,647.,i)*(1.-smooth(649.,660.,i)))
                if i>646:
                    fade=smooth(646.2,653.3,i)*(1.-smooth(661.,670.,i))
                    if idx:color=color*(1.-.764*fade)
                    else:color=color*(1.-.291*fade)
            if 623.<i<668.:
                closecore=smooth(623.,639.,i)*(1.-smooth(655.,668.,i))
                endcore=smooth(635.,648.,i)*(1.-smooth(653.,663.,i))
                # Foreshortening at the peak of the flare. The violet
                # edge reaches further than the dense primary jet.
                xx*=1.-.052*closecore-.133*endcore
                zz*=1.-.082*closecore-.172*endcore
                radius*=1.-.024*closecore-.062*endcore
                origin[0]-=s*.036*closecore;origin[2]+=.021*closecore
                if idx:
                    color=max(color,.957*endcore)
                else:
                    color*=1.-.303*endcore
            if 501.<i<553.:
                # Left wrist travels through the leg jet, then straightens.
                # The outside emitter clears the shoulder one beat later.
                sweep=smooth(501.,505.,i)*(1.-smooth(510.,515.,i))
                phase=smooth(512.,517.,i)*(1.-smooth(530.,542.,i))
                kick=smooth(519.,525.,i)*(1.-smooth(539.,553.,i))
                if not idx:
                    xx+=.113*sweep+.224*phase
                    zz-=.231*sweep+.327*phase
                    flux*=1.+.128*sweep+.266*phase
                    radius*=1.-.097*sweep+.036*phase
                else:
                    xx-=.179*sweep
                    zz-=.147*sweep
                    flux*=1.-.166*sweep+.092*kick
                    radius*=1.+.188*sweep+.103*phase+.188*kick
                    swirl+=.214*kick
            jet=np.array([s*xx,yy,zz])
            if 537.<i<670.:
                fire=smooth(537.,548.,i)*(1.-smooth(655.,670.,i))
                hard=fire*(.75+.25*smooth(578.,594.,i))
                # White core rides a little higher at the wrist. A short,
                # low-temperature shell stays visible around the glove.
                jc=origin+np.array([.004*s,.011,.034])
                grid.jet(jc,jet*.731,radius*(.419 if idx else .493),1.13*hard,3.91,slowt,2.936+idx,
                       color,.026*s*sin(.327*i+idx),.529,.083,.021)
                jp=jc-.034*jet+np.array([-.014*s,-.012,.012])
                spark=(.124+.073*smooth(581.,617.,i))*(1.-.35*smooth(632.,662.,i))
                pilot=unit(jet)*spark
                grid.jet(jp,pilot,radius*.401,.487*fire,2.14,slowt,8.955+idx,.0,.008*s,.815,.115,.083)
            if 545.<i<656.:
                # The outer cone lags behind the core. On the right this
                # leaves a pair of forks, overlapping the upward leg jet.
                welt=smooth(545.,567.,i)*(1.-smooth(622.,656.,i))
                basejet=jet*np.array([.79 if idx else .851,1.,.881])
                twist=np.array([-.025*s,-.016,-.127])*welt
                z1=origin+.124*jet+twist
                rr=radius*(.552 if idx else .447)
                grid.jet(z1,basejet,rr,welt*(.748 if idx else .385),2.29,slowt,11.847+idx*2.19,
                      color,.094*s*sin(i*.282+2.19*idx),1.526,.217,.313)
            if 500<i<521:
                # The ashy fringe rolls back outside the glove, the inner
                # flame stays narrow. The two flows have distinct ages.
                dock=smooth(500.,504.,i)*(1.-smooth(516.,521.,i))
                pt=origin+np.array([.008*s,-.017,.067])
                grid.puff(pt+[s*.067,.104,.164],[.229,.156,.417],dock*1.184,slowt*1.819,2.67+idx)
                grid.puff(pt+[s*.067,.153,.331],[.214,.188,.333],dock*.811,slowt*1.894,17.622+idx)
                if idx==0:
                    grid.puff(pt+[.159,-.18,-.453],[.169,.184,.363],dock*1.269,slowt*1.339,20.619)
                rim=pt+jet*.668
                grid.puff(rim+[s*.051,.061,.019],[.244,.21,.142],dock*.756,slowt*1.941,27.3+idx)
            if 501<i<517 and idx==1:
                hot=smooth(501.,506.,i)*(1.-smooth(511.,517.,i))
                grid.jet(origin+[.041,.112,.039],jet*.836+[.124,.067,.056],radius*1.312,.373*hot,1.82,slowt,31.997,.0,.073,1.622,.261,.281)
            grid.jet(origin,jet,radius*(.953-.117*smooth(503,557,i)+.136*smooth(641,655,i)+.153*idx*smooth(507,517,i)*(1.-smooth(542,553,i))),flux*(1.124+.703*smooth(652,665,i)),2.78,slowt,1.124+idx*2.264,color,.049*s*sin(i*.276+idx)-.019*recoil,swirl+.018-.195*smooth(656,660,i),.236,.117+.497*smooth(655,669,i),1.927*sin(front*pi)*(.693+.307*smooth(651.,668.,i)))
            if 633<i<674:
                film=smooth(633.,647.,i)*(1.-smooth(662.,674.,i))
                st=origin+np.array([.016*s,-.049,.044])
                vv=jet*.89+np.array([s*.06,.117,.047])
                grid.jet(st,vv,radius*.814,film*(.318+.582*smooth(644.,656.,i)),3.141,slowt,8.723+idx,.089+.394*idx,-.053*s,1.716,.143,.551)
        # The nozzles at the ankle light the ash cloud from below.
        if 488<=i<=673:
            rx,rz,rad,e=clock(i,[(488,.04,.01,.047,.004),(490,.05,.095,.083,.27),(494,.123,.365,.177,1.117),(502,.242,.612,.19,.94),
                 (510,.319,.757,.239,.983),(517,.483,.948,.31,.919),(524,.649,.47,.309,1.1),
                 (534,.303,.639,.282,1.206),(549,.176,.858,.272,1.521),(565,.187,.981,.221,1.659),
                 (577,.283,.823,.233,1.607),(586,.233,.788,.21,1.479),(602,.175,.919,.198,1.34),
                 (615,.114,.991,.213,1.161),(640,.088,1.043,.211,1.218),(654,.201,.997,.182,1.118),(664,.157,.979,.145,.984),(673,.183,.811,.128,.0)])
            j=ankle+np.array([s*.043,-.023,.037])
            if 500<i<519:
                run=smooth(500.,505.,i)*(1.-smooth(511.,519.,i))
                rad*=1.-.086*run
                rx*=1.-.424*run
                rz+=run*.119
                e*=1.+.176*run
            j[0]-=s*.071*smooth(520,540,i)*(1.-smooth(588,613,i))
            core=smooth(514.,534.,i)*(1.-smooth(587.,615.,i))
            j[1]-=.207*core
            j[2]-=.054*core
            e*=1.+.16*core
            rz*=1.+.067*core
            rx*=1.-.224*core
            rad*=1.+.023*core
            rz*=1.-.363*smooth(609,635,i)
            e*=1.-.21*smooth(602,631,i)
            rx*=1.+.719*smooth(590.,617.,i)
            if idx==1:rz*=.913
            spent=smooth(551.,571.,i)*(1.-smooth(604.,624.,i))
            e*=1.-.193*spent
            rad*=1.-.034*spent
            rz*=1.-.039*spent
            e*=1.-.233*smooth(492.,501.,i)*(1.-smooth(512.,517.,i))
            e*=1.-smooth(656.,665.,i)
            if 573.<i<665.:
                pad=smooth(573.,593.,i)*(1.-smooth(629.,653.,i))
                late=smooth(631.,649.,i)*(1.-smooth(657.,665.,i))
                rad*=1.+.024*pad-.127*late
                rz*=1.+.095*pad+.061*late
                e*=1.+.192*pad+.324*late
                j[0]-=s*(.014*pad+.036*late)
                j[2]+=.092*late
                if i>623.:
                    flight=smooth(623.,637.,i)*(1.-smooth(654.,665.,i))
                    j[2]+=(.115 if idx else .13)*flight
                    j[0]+=s*.035*flight
                    rz*=1.+.14*flight;rad*=1.-.026*flight;e*=1.+.27*flight
                    soft=smooth(623.,637.,i)*(1.-smooth(654.,659.,i))
                    rz*=1.-(.113 if idx else .086)*soft
                    e*=1.-(.296 if idx else .243)*soft
                    rad*=1.-.039*soft
                    j[0]-=.014*s*soft
                if idx:rx*=1.-.401*late;rz*=1.+.132*late
                else:rx*=1.-.467*late;rz*=1.-.064*late
            if 488.<i<553.:
                # Loose ash rolls outwards, while the first flame climbs the
                # shin. The ports on the trailing foot open about 80ms later.
                early=smooth(488.,492.,i)*(1.-smooth(498.,506.,i))
                kindle=smooth(491.,495.,i)*(1.-smooth(506.,514.,i))
                flick=smooth(509.,515.,i)*(1.-smooth(528.,541.,i))
                turn=smooth(516.,522.,i)*(1.-smooth(540.,553.,i))
                rx*=1.-.55*early-.38*kindle-(.1 if idx else .283)*flick
                if idx:
                    delay=1.-smooth(492.,497.,i)
                    e*=1.-.731*delay
                    rad*=1.-.318*delay
                    rz+=.177*kindle+.148*flick+.17*turn
                    e*=1.+.114*kindle-.225*flick-.078*turn
                else:
                    rz+=.185*early+.128*kindle+.127*flick
                    rad*=1.-.123*kindle-.166*flick
                    e*=1.+.287*early-.257*flick
                    j[0]+=.043*flick
                j[2]+=.055*kindle+.047*early
            grid.jet(j,(s*rx*.791,.111,rz*(1.068 if idx else .971)),rad*.819,e*1.126,1.69,slowt,5.42+idx*1.54,smooth(544,562,i),.066*s,1.37,.329,.426)
        if 660<=i<=715:
            length,rad,flux,density=clock(i,[(660,.461,.078,.46,.28),(667,.966,.135,.765,.57),(677,1.481,.161,.741,.86),
               (684,1.81,.229,.721,.91),(690,2.113,.258,.647,.86),(697,2.197,.269,.514,.647),
               (703,2.242,.252,.226,.338),(711,2.301,.209,.02,.074),(715,2.288,.262,.0,.0)])
            j=ankle+np.array([s*.014,.118,.087+.457*smooth(681,707,i)])
            length*=1.-.107*smooth(676,687,i)
            # Long, curved fans rise on the leeward side of each boot.
            tip=smooth(663.,676.,i)*(1.-smooth(691.,696.,i))
            curtain=smooth(679.,693.,i)*(1.-smooth(701.,709.,i))
            rad*=.928+.231*smooth(684.,697.,i)-.107*tip
            if idx:
                flux*=1.+.151*tip+.51*curtain
                density*=1.-.133*curtain
                rad*=1.+.088*curtain
            else:flux*=1.-.051*tip
            density*=1.01+.081*smooth(693.,703.,i)
            flux*=1.104+.076*smooth(692.,698.,i)
            length+=.219*smooth(660,667,i)*(1.-smooth(676,682,i))
            phase=smooth(681,707,i)
            X,drift=(.324,-.164) if idx==0 else (.307,-.314)
            j[0]+=(.108*phase+.027)*s
            j[2]+=.054*phase+.041*tip
            f=1.-(.027 if idx else .167)*smooth(686,697,i)
            if idx:f*=1.+.187*phase
            grid.jet(j,(s*length*(X+drift*phase),-.096,length),rad*(.723+(.288 if idx else .193)*phase),flux*f*(1.125 if idx else 1.054),
                2.49,slowt,15.+idx,-1.0,.035*s,.602,density*.692,.949)
            if idx and curtain>.001:
                # The following eddy is backlit on the right and keeps
                # climbing after the first fan's dense tongue breaks up.
                push=smooth(681.,703.,i)
                c=j+np.array([.111,-.11,.139+.122*push])
                grid.jet(c,(length*(.361-.179*push),-.032,.902*length),rad*.523,curtain*.817,
                    2.19,slowt,18.489,-1.,.027,.912,density*.446,.923)
        # Small annular wake, pressure falls off rapidly behind the wrist.
        if 494<=i<711:
            eps=control(i,[(494,.0),(496,.677),(501,.891),(517,.86),(533,1.039),(565,1.43),(621,1.26),(645,1.36),
                (653,1.72),(669,1.66),(687,1.471),(698,1.34),(707,.794),(711,.0)])
            t0=control(i,[(495,.86),(523,.67),(550,.358),(622,.438),(662,.684),(672,.85),(710,.69)])
            pt=palm*.944+elbow*.056+np.array([s*.052,-.061,.006])
            grid.jet(pt,(elbow-palm)*t0,.073-.029*smooth(622.,648.,i),eps*1.14*(1.-.57*smooth(644.,662.,i)),1.28,slowt,6.971+idx,.0,.022*s,1.216,.121,.054,0.,True)
    # The curtain of rolling vapour masks the hand-over between the two sets of plates.
    if 489<=i<=626:
        thick=control(i,[(489,.001),(498,.175),(505,.226),(513,.738),(521,.946),(531,1.48),(542,1.342),(551,1.12),(562,.514),(575,.24),(588,.138),(609,.105),(626,.0)])
        mid=p('Chest')
        for j in range(9):
            h=(j*.247+slowt*.63)%2.2
            pt=mid+np.array([.182*sin(5.7*h+slowt*3.7+j),-.331-.103*sin(j*4.+slowt*4.81),h-1.08])
            grid.puff(pt,[.259+.122*sin(j),.173,.418],thick*1.322*smooth(.094,.413,h)*smooth(2.21,1.852,h),slowt*1.899,j+1)
        ground=control(i,[(490,0.),(507,.113),(522,.154),(541,.314),(564,.34),(577,.318),(592,.112),(607,.01)])
        for s in [-1,1]:
            grid.puff([s*.961,.141,.161],[1.003,.472,.283],ground*.766,slowt*1.238,s+5.25)
        if 506<=i<593:
            level=control(i,[(506,.0),(517,.109),(524,.59),(546,1.2),(556,1.09),(572,1.07),(584,.464),(593,.0)])
            for idx,side in enumerate((-1.,1.)):
                origin=p('Boot'+('.R' if side<0 else '.L'))+np.array([.086*side,-.012,.017])
                grid.puff(origin,[.217,.259,.373],level*1.031,slowt*2.167,12.37+idx,.292)
                grid.puff(origin+[side*.28,-.086,-.023],[.581,.31,.231],level*.872,slowt*2.48,19.61+idx,.119)
        # Dust blowing along both sides of the roadway.
        haze=control(i,[(489,0.),(501,.067),(524,.213),(549,.423),(572,.41),(583,.143),(601,.045),(626,.0)])
        for side in (-1.,1.):
            for k in (0,1):
                grid.puff([side*(.754+.423*k+.033*slowt),-.361+.169*k,.063+.077*sin(slowt+k)**2],
                    [.648,.278,.182-.049*k],haze*.619,slowt*1.351,11.+side+k*.472)
    return grid
