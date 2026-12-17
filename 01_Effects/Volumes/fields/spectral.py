"""OpenVDB emissive spectra. Spatially advected eddies, separated edge hues and a
secondary extinction grid. Commands use the same measured world space as take.py."""
from pressure import *
from scipy.spatial.transform import Rotation as Rot
def screen_coords(rec,role,angle):
    return {key:Rot.from_euler('z',-angle,degrees=True).apply(value) for key,value in rec['cast'][role]['world'].items()}
def spectrum_lut(keys):
    data=np.array(keys,float)
    sample=np.linspace(0.,1.,128)
    return np.stack([np.interp(sample,data[:,0],c) for c in data.T[1:]],1).astype(np.float32)
prismatic=spectrum_lut([(0.,1.,.323,.002),(.058,1.,.125,.002),(.128,1.,.028,.037),(.255,1.,.002,.321),
           (.36,.891,.001,.831),(.429,.467,.012,1.),(.573,.168,.044,1.),(.673,.013,.213,.993),
           (.784,.006,.677,.971),(.842,.006,.845,.371),(.916,.012,.856,.116),(.962,.986,.71,.015),(1.,1.,.323,.002)])
cerulean=spectrum_lut([(0.,.924,.019,.431),(.09,.723,.004,.781),(.19,.442,.003,.864),(.39,.027,.028,.977),
              (.55,.004,.177,1.),(.706,.002,.561,.934),(.817,.007,.925,.581),(.884,.186,.961,1.),(1.,.924,.019,.431)])
corona=spectrum_lut([(0.,1.,.326,.004),(.149,1.,.854,.326),(.32,1.,.526,.161),(.529,1.,.108,.014),
            (.706,1.,.026,.012),(.861,1.,.007,.257),(1.,1.,.326,.004)])
class Gas(Pressure):
    def __init__(self,lo,hi,dx):
        super().__init__(lo,hi,dx)
        self.red=self.flame;self.green=self.vector;self.blue=np.zeros_like(self.red)
    def save(self,name,f):
        return write_grids(name,f,(('density',self.d),('ir',self.red),('vis',self.green),('plasma_blue',self.blue)),self.step,self.lo)
    def ray(self,base,vector,radius,gain,now,seed,phase,spread=.0,bend=0.,blur=.0,turb=1.,speed=2.1,
                 film=.8,white=.01,decay=.5,curve=prismatic,flatten=.86,density=.114):
        if radius<.01 or gain<.004:return
        # A curved ribbon of radiating plasma with opposed eddies and a diffuse sheath.
        vec=np.asarray(vector,dtype=np.float32);o=np.asarray(base,np.float32)
        L=np.linalg.norm(vec)
        if L<.03:return
        fw=vec/L
        right=unit(np.cross(fw,[0.,1.,0.])).astype(np.float32)
        if np.linalg.norm(right)<.001:right=np.array([1.,0.,0.],np.float32)
        up=unit(np.cross(fw,right)).astype(np.float32)
        pad=radius*1.43+.051+abs(bend)
        s,x,y,z=self.box(o+np.minimum(0,vec)-pad,o+np.maximum(0,vec)+pad)
        x=x-o[0];y=y-o[1];z=z-o[2]
        u=fw[0]*x+fw[1]*y+fw[2]*z
        t=clamp(u/L)
        scale=radius*(blur+(1.-blur)*(.218+.773*np.sqrt(t)))+.013
        v=right[0]*x+right[1]*y+right[2]*z-4.*bend*(1.-t)*t
        w=(up[0]*x+up[1]*y+up[2]*z)/flatten
        soft=radius*.27
        bound=(u>-soft)&(u<L+.21*radius)&(v*v+w*w<(1.45*scale)**2)
        if not np.any(bound):return
        u=u[bound];v=v[bound];w=w[bound];scale=scale[bound];t=t[bound]
        d=1.751/radius;adv=u-speed*now
        axial=adv*d*.697+seed*.911
        nx=d*v+9.11*seed;ny=d*w-5.25*seed
        h=noise(axial,nx,ny)
        p=noise(axial*1.37+17.16,ny*1.07,nx*1.104)
        g=noise(axial*2.84-.147*p,nx*3.15+h*.51,ny*3.12)
        q=noise(axial*6.51+.451*h,ny*6.991+seed*2.11,nx*7.06)
        vort=noise(axial*3.2+1.071*h-.37*p,ny*4.77+.8*p,nx*4.351+.62*g)
        r=noise(axial*12.16,ny*13.22,nx*14.11+seed*4.334)
        k=noise(axial*23.14,nx*24.33,ny*22.21)
        y0=v/scale+turb*((.2+.112*t)*h+.076*g+.036*np.cos(axial*1.611-seed))
        z0=w/scale+turb*((.188+.141*t)*p+.042*q+.025*np.sin(axial+seed))
        radial=np.sqrt(y0*y0+z0*z0)+.0001
        taper=smooth(-soft,soft*.61,u)*smooth(L+.206*radius,L-.312*radius,u)
        chop=.513*g+.29*q+.209*r+.154*k
        f=clamp(1.-radial+.317*turb*chop+.183*vort)
        # The visible currents live on narrow surfaces folded by the flow.
        sheet=np.exp(-np.square(5.27*(.341*h+.243*g+.19*p+.081*q-.473*radial+.28)))
        grain=clamp(.496+(.298*h+.481*chop+.073*k))
        cap=clamp(f*.967+.062)
        crest=(.002+2.063*cap**2.69)*(.068+.864*grain**2.731+1.077*sheet)*smooth(.0,.213,f)
        sheath=smooth(1.04,.19,radial-.089*chop)
        w=clamp((1.42-.648*radial-.196*t)*(.574+.28*h+.19*p+.266*chop))
        filaments=.041+3.26*clamp(.079+.348*vort+.352*g+.421*q+.241*r)**1.863
        emission=gain*filaments*(.233+1.06*clamp(.463+.46*h+.317*g+.319*chop))*taper*np.exp(-decay*t)*(film*crest*(.076+1.108*w)+(.306-.278*film)*sheath*(.192+.64*w))
        hue=phase+spread*t+.026*(h-p)*turb+.026*radial+.0098*chop
        ix=((hue-np.floor(hue))*127.).astype(np.int32)
        mix=clamp(white*(.248+1.41*f**2)*(.736+.349*chop))
        down=emission*(1.-mix);flat=emission*mix
        for j,layer in enumerate([self.red,self.green,self.blue]):
            sub=layer[s];sub[bound]+=flat+curve[ix,j]*down
        self.d[s][bound]+=density*sheath*taper*(.269+.696*w)
def plasma_threads(a,i,m,t):
    # Follow three strips down the outside of the front thigh and the wrists.
    # Offsets are in the rider's forward plane, not calculated from camera pixels.
    def control1(p):return control(i,p)
    pwr=control1([(1146,.0),(1150,.02),(1155,.477),(1159,.861),(1164,1.059),
              (1169,.994),(1176,.873),(1183,.807),(1188,.433),(1194,.126),(1199,.0)])
    fresh=control1([(1146,.603),(1152,1.261),(1157,1.213),(1161,1.139),(1165,.0)])
    if fresh>.0:
        top=(m['Femur.R']+[.0,-.063,.023])
        knee=m['Shin.R']+np.array([-.038,-.117,.03])
        begin=top+[-.035,.0,.188]
        arc=(knee-begin)*(.397+.624*smooth(1146.,1158.,i))
        a.ray(begin,arc,.073,.596*fresh,t,57.864,.153,.089,bend=-.02,blur=.679,turb=.998,
            speed=2.133,film=.969,white=.096,decay=.061,curve=corona)
    if pwr<.002:return
    for j,side in enumerate(('.R','.L')):
        for h,part in enumerate(('Cuff','Shin')):
            base=m[part+side]
            distal=m[('Palm' if h==0 else 'Boot')+side]
            theta=unit(distal-base)
            # Inhaling blue at the upper tips, a much tighter ruby centre
            # and a sulfur-yellow point rolling round the lower edge.
            scale=pwr*(.681 if h and not j else .169 if h else .292 if not j else .161)
            if h:
                scale*=smooth(1150.,1157.,i)
                scale*=1.+.183*smooth(1164.,1173.,i)
                if j:scale*=.581
            if not h:
                scale*=1.-.847*smooth(1163.,1175.,i) if j else 1.-.805*smooth(1168.,1186.,i)
            if scale<.004:continue
            sign=2.*j-1.
            pos=base+np.array([sign*(.021 if not h else .123 if not j else .071),-.081 if not h else -.113,.0])
            t1=t*.917
            t0=t1+.035*h
            radius=.089 if not h else .115
            for n,(fraction,hue,size,light,extent) in enumerate([
                 (.034,.759,1.24,1.993,.179),(.235,.705,1.021,1.394,.143),(.433,.258,.937,1.756,.134),
                 (.657,.047,.817,1.293,.108),(.82,.966,.773,1.526,.104)]):
                q=pos+(distal-base)*(fraction*(.817 if h else .951))
                v=-theta*extent+np.array([sign*.048,.0,.061])
                if n in [3,4]:v*=-.683
                if j and h:
                    v[0]*=.247;v[1]+=.084
                    if n>=2:continue
                if not h and not j:
                    w=smooth(1160.,1172.,i)
                    # At full flexion the spread becomes a fine line.
                    v*=1.-w*.836
                a.ray(q,v,radius*size,light*scale,t0,j*16+h*8+n+179.1,hue,.036,bend=.032*sign,
                   blur=.609,turb=1.274,speed=1.62,film=.933,white=.006,decay=.483)
    if 1152<=i<1196:
        # A separate blue stream behind the three fins at the neck.
        slot=m['Upper.R']+[.047,-.082,.034]
        how=control1([(1152,.0),(1157,.729),(1164,1.07),(1173,1.331),(1179,.731),(1186,.368),(1196,.0)])
        a.ray(slot,(-.427,.03,.061),.083,how*.611,t,235.11,.667,.037,bend=-.062,blur=.413,turb=1.236,film=.942,white=.139,decay=.89)
        a.ray(slot+np.array([.047,-.093,-.013]),(-.166,-.047,.083),.089,how*.944,t,437.313,.193,.24,bend=.028,blur=.513,turb=1.026,film=.961,white=.157,decay=.513)
    if 1164<=i<1196:
        glow=control1([(1164,.0),(1167,.417),(1173,1.039),(1179,1.),(1188,.616),(1196,.0)])
        start=m['Shin.R']+np.array([-.061,-.168,-.086])
        end=m['Cuff.R']*.344+m['Palm.R']*.656+np.array([.039,-.169,.104])
        for j,(hue,dx) in enumerate(((.015,.0),(.718,.043),(.182,.079))):
            a.ray(start+[dx,.0,.0],end-start,.038,(.087-.05*smooth(1164,1170,i)*smooth(1189,1181,i))*glow,t,877.48+j,hue,.034,bend=-.039,
                  blur=.639,turb=1.062,speed=4.2,film=.912,white=.183,decay=.371)
def elevated_threads(g,i,m,t,rec):
    # The three raised vanes turn towards camera as the fist closes.
    # Advect their light in arm space. The red, white and cyan streaks are
    # separated in depth, and taper away from the lower visor.
    pulse=control(i,[(1163,.0),(1166,.619),(1170,.926),(1174,1.26),(1179,1.4),
                     (1181,1.084),(1184,.891),(1186,.471),(1189,.0)])
    if pulse<.009:return
    frame=Rot.from_quat(np.roll(rec['cast']['boost']['rot']['Cuff.R'],-1))
    src=m['Palm.R']+np.array([.014,-.062,.007])
    u=m['Cuff.R']
    tr=control(i,[(1163,-71.),(1168,-52.),(1174,-34.),(1180,-42.),(1184,-49.),(1188,-61.)])
    for j,z in enumerate([-.051,.0,.054]):
        q=src+[z*.39,.023*j,.013*j]
        ang=tr+33*(1-j)
        endpoint=u+(frame*Rot.from_euler('z',ang,degrees=True)).apply([-.119,.0,.176])
        target=q+[z*1.6-.126,.01,-.547]
        a=endpoint*.508+target*.492
        a[1]=q[1]-.126
        vec=a-q
        # The white compression line is bordered by magenta and turquoise
        # exhaust pulling down from the fan. Cooler at the tips.
        g.ray(q,vec*.771,.037,pulse*.373,t,803.17+j,.09 if j==0 else .261,.061,
              bend=.004,blur=.573,turb=.496,film=.612,white=.194,decay=.327)
        g.ray(q+.558*vec,vec*.323,.036,pulse*.471,t,817.83+j,.691 if j else .229,.078,
              bend=.007,blur=.74,turb=.624,film=.537,white=.148,decay=.381)
        g.ray(q,vec*.787,.02,pulse*.764,t,898.49+j,.123,.17,
              bend=.0,blur=.784,turb=.431,film=.48,white=.648,decay=.472)
    # The charged gauntlet overlaps the thigh at full extension in the gate.
    # Draw two physically separate layers, a warm jet and a broad diffusion.
    x=control(i,[(1163,.0),(1171,.692),(1176,1.21),(1182,1.224),(1186,.14),(1189,.0)])
    q=src+np.array([-.029,-.166,.052])
    g.ray(q,[-.173,-.034,-.366],.087,x*.47,t,518.1,.171,.05,bend=-.021,blur=.731,turb=1.18,speed=2.344,film=.83,white=.223,decay=.418,curve=corona)
    g.ray(q+[-.137,.073,-.287],[-.093,.028,-.413],.078,x*.235,t,521.61,.122,.023,bend=-.046,blur=.579,turb=1.13,speed=2.396,film=.91,white=.093,decay=.381,curve=corona)
    # Hot edge at the opposite elbow is a short secondary exhaust.
    slot=m['Palm.L']+[.011,-.131,.023]
    g.ray(slot,[.116,.01,.079],.085,pulse*.186,t,712.33,.082,.101,
        bend=-.033,blur=.66,turb=1.171,film=.846,white=.161,decay=.193)
def charge_frame(f,rec,dx):
    i=rec['source'];t=(i-1178)/24.
    m=screen_coords(rec,'boost',42.57)
    # Keep the upper part of the frame free for the tip of the mask.
    a=Gas([-3.031,-1.15,-.014],[2.744,1.38,2.98],dx)
    center=m['Chest'];head=m['Head'];leg=m['Shin.R'];foot=m['Boot.R']
    def key(table):return control(i,table)
    if 1146<=i<1199:plasma_threads(a,i,m,t)
    if 1163<i<1189:elevated_threads(a,i,m,t,rec)
    if i<1179:return a
    # In the first eight exposures three distinct puffs open around the forearms.
    pulse=key([(1178,.0),(1179,.126),(1182,1.01),(1185,.94),(1188,.522),(1195,.754),(1204,.49),(1209,.03),(1210,.0)])
    spread=key([(1178,.1),(1181,.39),(1184,.714),(1188,.852),(1195,1.19),(1201,1.152),(1209,1.39)])
    rotation=key([(1179,.04),(1181,-.025),(1182,.031),(1184,.304),(1186,.418),(1188,.616),
              (1189,.774),(1190,.795),(1191,.987),(1192,1.123),(1193,1.291),(1195,1.451),
              (1196,1.46),(1197,1.589),(1198,1.76),(1199,1.922),(1200,2.098),(1203,2.311),(1208,2.287)])
    for j,(sign,suf) in enumerate([(-1.,'.R'),(1.,'.L')]):
        shoulder=m['Upper'+suf];elbow=m['Cuff'+suf]
        # Contrasting first front along each shoulder.
        if pulse>.012:
            cool=smooth(1185.,1189.,i)*(1.-smooth(1191.,1199.,i))
            blue=1.-cool*(.677 if not j else .407)
            inward=smooth(1182.,1189.,i)*smooth(1196.,1190.,i)
            goldline=key([(1180,.12),(1184,1.),(1189,.352),(1194,.934),(1203,.91)])

            src=.73*shoulder+.27*elbow+np.array([sign*.011,.079,-.048])
            x=sign*(.129+.494*spread)*(1.-.51*inward)
            z=.116+.218*spread+.091*sign
            a.ray(src,(x,.127,z),.336*spread+.064,pulse*.463*blue,t,5.+j,rotation-.016,.061,
                    bend=-sign*.066,blur=.579,turb=1.574,speed=1.717,film=.91,white=.019,decay=.427)
            a.ray(src+[-.027*sign,-.034,.013],(sign*.352*spread,.01,-.61*spread),.331*spread+.039,
                    .418*pulse*blue,t,9.62+j,rotation-.047+.027*sign,.051,bend=.096*sign,blur=.722,speed=1.263,film=.961,turb=1.441,decay=.548)
            a.ray(elbow+[.0,-.041,.0],(-.19*sign,.26,.283),.244*spread+.071,pulse*.368*blue,t,12.73+j,rotation-.102,.111,
                    bend=-sign*.06,blur=.654,turb=1.293,speed=.871,film=.88,white=.042,decay=.241)
            # White and amber capillary currents turn outwards at the wrists.
            p0=key([(1179,.0),(1182,.637),(1184,.338),(1189,.737),(1196,1.234),(1201,1.96),(1204,1.47),(1208,.581),(1210,.0)])
            a.ray(shoulder+np.array([sign*-.104,-.23,-.041]),(sign*.476,.045,.039+.181*sign),.138,
                  p0*1.724*goldline,t,48.36+j,.074,.123,bend=-.037*sign,blur=.571,turb=1.217,speed=3.491,film=.893,white=.235,decay=.791,curve=corona)
            if 1181<=i<=1201:
                a.ray(src+[.007,-.117,.021],(sign*.378,-.054,-.449*spread),.193,pulse*.496*blue,t,377.19+j,
                    rotation-.136,.046,bend=-sign*.119,blur=.489,turb=1.996,speed=2.716,film=.964,white=.047,decay=.624)
    extent=key([(1184,.0),(1193,.331),(1199,.48),(1202,.573),(1206,.716),(1211,.98),(1215,1.092),(1221,1.214),(1244,1.126),(1253,1.267)])
    amplitude=key([(1188,.0),(1195,.083),(1201,.485),(1204,.914),(1209,1.029),(1217,.974),(1224,.858),(1239,.846),
            (1242,.692),(1246,1.238),(1249,.964),(1252,.787),(1253,.412),(1254,.167),(1256,.0)])
    if amplitude>.003:
        phase=key([(1195,.273),(1199,-.061),(1200,.009),(1202,.277),(1204,.147),(1207,.113),(1212,.129),(1216,.194),(1221,.235),
                       (1226,.293),(1231,.331),(1238,.369),(1246,.362),(1251,.324),(1254,.413)])
        for j,s in enumerate([-1.,1.]):
            opening=smooth(1204.,1219.,i)
            # Pressure rises on the inside of the span. The forward lobe
            # separates from the horizontal blue streamer and rolls up behind the shoulder.
            roll=smooth(1215.,1229.,i)*smooth(1251.,1240.,i)
            origin=center+np.array([s*(.106+.052*opening),.106+.076*opening,.314+.024*j])
            clarity=key([(1195,.53),(1203,.673),(1208,.714),(1214,.879),(1218,.537),(1224,.439),(1230,.368),
                         (1236,.647),(1241,.462),(1246,.889),(1250,.713),(1253,.676),(1255,.461)])
            for k,(angle,dx0,scale,rad,powr,col,white) in enumerate([
                       (.267,.17,.941,.313,.451,.0,.005),(.653,.041,1.14,.421,.486,.173,.001),
                       (.994,.049,.939,.437,.351,.196,.001),(.075,.081,.89,.29,.135,-.229,.001)]):
                angle+=(.053 if j else -.19)+.084*sin(t*1.481+1.38*k+.34*j)
                if k==3 and not j:angle-=.191
                angle+=.372*smooth(1213,1224,i)*(.117 if j else 1.)+.1*sin(t*2.74-.36*k)
                if k==0:
                    angle+=(-.149 if not j else .084)*smooth(1206.,1214.,i)
                if k==3:angle-=.16
                n=(1.711+.221*j)*scale*extent*(1.-.188*smooth(1215,1226,i)*(1.-.773*j))
                if not j:
                    angle+=roll*([.553,.193,.032,.198][k])
                    n*=1.-.137*roll
                v=np.array([s*cos(angle),dx0,sin(angle)])*n
                brightness=amplitude*powr*clarity*(1.-.36*smooth(1199,1207,i)*smooth(1217,1212,i))*(.339 if not j else .544)*(1.-.829*smooth(1249,1255,i))
                progress=phase+col+.011*j-.055*math.sin(t*1.946)*smooth(1211,1203,i)
                if k==0 and 1199<=i<=1219:
                    leader=smooth(1199,1206,i)*smooth(1219,1213,i)
                    rad*=1.-.423*leader
                    brightness*=1.+.69*leader
                if k and k<3:
                    mix=smooth(1208,1218,i)
                    progress=(1.-mix)*progress+mix*((.667+.014*k) if not j else (.451+.034*k))
                if not j and not k:progress+=.331*smooth(1208,1217,i)
                if not j and k==3:progress+=.536*smooth(1202,1212,i)
                # The plume over the advanced leg rolls on a different axis.
                root=smooth(1196,1204,i)*smooth(1219,1213,i)
                progress-=root*(.07 if k else .136)
                brightness*=1.-root*(.39 if j==0 else .181)
                if k<3 and not j:
                    brightness*=1.-.116*smooth(1215,1228,i)
                    v[0]*=1.+.183*smooth(1215,1226,i)-.217*roll
                    brightness*=1.+roll*(.86 if k<2 else .607)
                    progress-=.021*roll
                if not j and k==3:brightness*=1.-.527*roll
                adv=key([(1196,.017),(1204,.062),(1208,.108),(1215,.148),(1224,.218),(1241,.252),(1251,.317)])
                a.ray(origin+[s*.034*k,.097*k,.004*k],v,rad*(.447+.698*extent),brightness,t,19.2+3.137*j+k*2.5,progress,
                     adv*(.563 if k in (1,2) else 1.),bend=(.131+.034*sin(t*6.))*s*(-1 if k%2 else 1),blur=.258,turb=2.016,speed=2.14-.363*k,film=.966,white=white,decay=.186+.271*j)
            direct=smooth(1198,1206,i)*smooth(1219,1211,i)
            if direct>.001:
                v=np.array([s*1.81,-.057,.486+.392*s])*extent
                a.ray(origin+[-.03,-.174,-.057],v,.198,direct*amplitude*(1.416 if j else .893),t,278.+j,.086+.043*j,.164,
                       bend=.073,blur=.373,turb=.937,speed=3.28,film=.942,white=.048,decay=.48)
                v=np.array([s*2.04,.027,.057+.162*s])*extent
                a.ray(origin+[.002,.014,-.076],v,.152,direct*amplitude*.586,t,277.+j,.176,.092,
                       bend=.029,blur=.381,turb=1.114,speed=3.976,film=.929,white=.013,decay=.64)
            # Hot root remains magenta even as the outer fluid cools.
            a.ray(origin+[.0,-.062,.0],(s*.834,-.063,.108+.153*s),.287,
                 amplitude*.449*clarity,t,36.+j,phase*.118+.094,.116,blur=.583,turb=.944,film=.78,white=.006,decay=.7)
            if not j and roll>.003:
                # Cool outer wall / violet recirculation front.
                a.ray(origin+[-.365,.106,.097],[-.521,.072,.917],.416,roll*.314,t,591.662,.583,.19,
                    bend=.121,blur=.322,turb=1.779,speed=1.434,film=.949,white=.006,decay=.288)
                a.ray(origin+[-.091,-.146,.008],[-.52,-.069,.337],.287,roll*.392,t,589.741,.368,.102,
                    bend=-.09,blur=.578,turb=1.728,speed=2.438,film=.912,white=.017,decay=.877)
            if i>=1214:
                a.ray(origin+[s*.166,-.192,.053],(s*.816,-.063,.252+.191*s),.263,
                    amplitude*smooth(1214,1222,i)*.16,t,45.+j,.304,.071,blur=.677,turb=1.35,film=.94,white=.002,decay=.72)
            if i>=1203:
                # Short curling streams roll back over the elbow, catching a denser front of gas.
                o=origin+np.array([s*.329,-.22 if not j else -.096,.011])
                direction=(s*(.337+.156*sin(5.*t)),.127,-.574+.053*sin(t*8.+j))
                light=.342*amplitude*smooth(1203,1216,i)*(.451+.651*clarity)*(.763 if not j else 1.)
                a.ray(o,direction,.246,light,t,58.429+j,.165 if j else .263,.078,bend=.179*s,blur=.641,turb=1.934,film=.946,white=.01,decay=.57)
            if i>=1204:
                # Short, optically thin filaments follow the longer upper lobe.
                for index,theta in enumerate((.02,.484,1.016)):
                    angle=theta+(.136 if j else -.228)+.167*sin(t*3.911+index)*opening
                    if not j:angle+=roll*(.517-.148*index)
                    span=extent*(1.329+.379*cos(t*1.97+index*2.))
                    start0=origin+[s*(.105+.156*index),-.127+.097*index,.048*index]
                    hue0=(.193+.169*index) if j else (.281+.156*index)
                    a.ray(start0,[s*span*cos(angle),-.034,span*sin(angle)],.16+.021*index,.215*amplitude*clarity*opening,
                        t,372.491+j*7+index,hue0,.147,bend=(-1 if index==1 else 1)*.133,blur=.286,turb=2.131,speed=3.461,film=.963,white=.146,decay=.606)
                # A brief warm cone projects ahead of each colder cloud.
                heat=smooth(1204.,1216.,i)*(1.-smooth(1239.,1247.,i))
                if heat>.0:
                    a.ray(origin+[s*-.061,-.343,.013],(s*.671,-.186,.143+.207*s),.183,
                        heat*(.933+.103*sin(t*12.18))*(1.128 if j else .587)*amplitude,t,71.366+j,.076,.276,bend=.033*s,blur=.412,turb=1.819,speed=2.974,film=.916,white=.137,decay=1.34,curve=corona)
        if i<=1224:
            # The lower cyan curl separates from the upper magenta jet.
            how=key([(1195,.01),(1200,.7),(1208,1.16),(1216,.982),(1223,.06)])
            a.ray(center+[-.164,-.023,.093],(-.834,-.061,-.123),.249,how*.712,t,13.711,.813,-.049,
                       bend=-.096,blur=.483,turb=1.812,speed=1.74,film=.954,white=.053,decay=.436)
        a.ray(leg+[.0,.014,-.096],(.087,.173,.513),.306,amplitude*.533*(1.-.988*smooth(1205,1219,i)),t,30.48,phase*.17+.617,.072,
            bend=-.164,blur=.531,turb=1.327,speed=1.3,film=.81,decay=.733)
        a.ray(center+[.19,.163,.262],(.186,.037,-.711),.347,amplitude*.256,t,27.53,phase*.29+.1,.127,
            bend=.031,blur=.55,turb=1.117,speed=1.416,decay=.88)
    if 1201<=i<=1254:
        # The blue underwing outlasts the first two magenta pulses.
        filament=key([(1201,.0),(1205,.481),(1210,.986),(1217,1.094),(1225,1.258),
                      (1231,.927),(1239,.638),(1245,.39),(1251,.78),(1254,.0)])
        height=key([(1201,.0),(1206,-.009),(1211,.064),(1217,.021),(1223,-.098),
                    (1229,-.094),(1239,.078),(1247,.148),(1255,.047)])
        warm=key([(1201,.16),(1206,.141),(1211,.124),(1219,.256),(1229,.271),(1242,.304)])
        q=center+np.array([-.183,.05,.344+height])
        roll=smooth(1215.,1229.,i)*smooth(1251.,1240.,i)
        a.ray(q,(-1.542+.532*roll,-.121,-.093+.178*roll),.173,.634*filament*(1.-.483*roll),t,315.073,warm,.372,
              bend=.019,blur=.526,turb=1.336,speed=3.667,white=.057,film=.881,decay=.373)
        q+=np.array([-.757,.063,-.106])
        a.ray(q,(-1.72,.321,-.152),.298,.289*filament*(1.-.733*roll),t,373.21,.521,.169,
              bend=.066,blur=.783,turb=1.733,speed=2.423,white=.0,film=.938,decay=.773)
        q=center+np.array([.073,-.221,.361+height*.5])
        a.ray(q,(1.143,-.03,.392),.157,.692*filament*(1.+.218*roll),t,331.264,.148,.271,
              bend=.017,blur=.718,turb=1.224,speed=3.001,white=.136,film=.901,decay=.749)
    if 1197<=i<=1216:
        # Two jets cross the white centre. A shorter rebound across the hip
        # remains distinct from the blue exhaust over the trailing elbow.
        arc=key([(1197,.0),(1201,1.36),(1204,1.16),(1209,1.37),(1213,1.), (1216,.0)])
        band=key([(1197,.064),(1201,.127),(1205,.222),(1209,.638),(1213,.854),(1216,.871)])
        p=m['Upper.R']+[-.109,-.26,-.079]
        a.ray(p,[-.312,-.038,-.697],.083,arc*.643,t,443.034,.118,.037,bend=-.042,turb=1.47,speed=3.28,film=.926,white=.186,curve=corona)
        a.ray(p+[-.173,.116,-.341],[-.961,.097,-.312],.269,arc*.252,t,445.039,band,.097,bend=-.067,turb=1.833,speed=1.97,film=.942,white=.007)
    if i>=1178:
        # A high-voltage return climbs through the outside of the shin.
        # The foot is dark until the field closes through the floor.
        stream9=key([(1178,.0),(1184,.42),(1189,.81),(1197,1.13),(1201,1.46),(1209,1.926),
                    (1212,.878),(1217,1.206),(1223,1.711),(1228,2.362),(1234,1.771),(1241,1.73),
                    (1247,2.073),(1250,1.692),(1252,1.436),(1254,.612),(1255,.013)])
        stream9*=1.-.69*smooth(1205,1218,i)
        q=foot+[-.037,-.141,.041]
        v=leg+[-.045,-.141,.139]-q
        a.ray(q,v,.176,stream9*.419,t,24.491,.077,.07,bend=.067,turb=1.436,speed=2.412,film=.963,white=.042,curve=corona)
        a.ray(q+[-.011,.02,-.03],v*.894,.143,stream9*.559,t,28.451,.145,.071,bend=-.057,turb=1.339,speed=3.427,film=.941,white=.028,curve=corona)
        if i>=1197:
            a.ray(leg+[-.137,-.212,-.035],(-.311,-.013,.334),.181,stream9*.144*smooth(1228,1210,i),t,77.42,.701,.065,bend=.071,turb=1.421,speed=2.6,film=.951,white=.021)
    if i>=1199:
        pwr=.218*key([(1199,.0),(1204,.262),(1213,.886),(1221,1.375),(1225,1.329),(1239,1.816),(1246,2.47),(1252,2.99),(1255,.85)])
        a.ray(leg+[-.03,-.15,-.06],(.087,.196,.526),.201,pwr*.559,t,61.635,.24,.097,bend=.052,blur=.81,turb=1.477,film=.911,white=.053,curve=corona)
        a.ray(leg+[-.061,-.16,-.021],(-.239,-.134,-.415),.24,pwr*.413,t,73.324,.234,.031,bend=.119,blur=.833,turb=1.89,film=.952,white=.041,curve=corona)
        a.ray(foot+[0.,-.118,-.08],(.071,-.04,.433),.213,pwr*.84,t,63.144,.15,.032,bend=-.036,blur=.716,turb=1.31,film=.95,white=.036,curve=corona)
        a.ray(foot+[0.,-.186,-.08],(.452,.022,.078),.171,pwr*.741,t,64.127,.331,.05,bend=.049,blur=.691,turb=1.681,film=.82,white=.02,curve=corona)
    if 1201<=i<1255:
        # A dish-shaped recess above the collar. The two tongues of exhaust
        # accelerate round it, exposing the visor and the cross-strap inside the
        # V while the tips of the plumes stay blue and relatively transparent.
        t=smooth(1201.,1215.,i)*smooth(1255.,1247.,i)
        stencil=smooth(1211.,1218.,i)*smooth(1255.,1245.,i)
        blocks,x,y,z=a.box((-3.1,-1.4,.386),(2.9,1.41,3.11))
        # Variation is defined in the actor frame. It travels with the neck,
        # never with the camera.
        u=x-head[0]-.016-.065*(z-1.2)
        horizontal=np.clip((-x-.48)/1.27,.0,1.)
        core=np.exp(-np.power(u/.16,2)-np.power((z-1.406)/.292,2))
        close=np.exp(-np.power(u/.397,2)-np.power((z-1.291)/.318,2))
        edge=np.clip((np.abs(u)-.7)/1.34,.0,1.)
        collar=np.exp(-np.power((z-1.046)/.237,2))
        thin=1.-np.minimum(.962,stencil*(.598*core+.35*close)+t*(.123*edge+.231*horizontal))
        cold=1.-.694*horizontal*collar*t
        a.red[blocks]*=thin*cold
        a.green[blocks]*=thin*(1.-.37*horizontal*collar*t)
        a.blue[blocks]*=thin*(1.-.176*horizontal*collar*t)
        a.d[blocks]*=1.-np.minimum(.929,close*.83*stencil+horizontal*.378*t)
    return a
def rayframe(rec):
    r=rec['rotation']
    rot=Rot.from_quat([*r[1:],r[0]]).as_matrix()
    return np.array(rec['eye']),rot[:,0],rot[:,1],-rot[:,2],rec['lens']*480./36.
def rayloc(rec,x,y,dist):
    p,u,v,w,f=rayframe(rec)
    return p+dist*(w+((x-240.+480.*rec['shift'][0])*u+(135.-y+480.*rec['shift'][1])*v)/f)
def rigpoint(rec,who,k,point,root=None):
    r=rec['cast'][who]['rot'][k];p=np.array(rec['cast'][who]['world'][k])
    v=Rot.from_quat([*r[1:],r[0]]).apply(point)
    return p+(v if root is None else root.apply(v))
def ascent_frame(f,rec,dx):
    i=rec['source'];t=(i-1386.)/56.
    p,u,v,w,F=rayframe(rec)
    # Transfer the distal and proximal jet attachment points in the stored
    # skeleton space. The position moves with the actual bones.
    ports=[('Shin.L',[(.16738,-.059166,.158499),(.184496,.07172,.185)]),
      ('Cuff.L',[(.13901,-.08564,.17948),(.18275,-.01945,.19699),(.13683,.04512,.17948)])]
    arcs=[]
    for n,(name,local) in enumerate(ports):
        gain=smooth(1384. if not n else 1390.,1393. if not n else 1401.,i)
        if gain<.021:continue
        for j,d in enumerate(local):
            pin=rigpoint(rec,'boost',name,d)
            at=pin-p
            z=np.dot(at,w)
            x=240.+F*np.dot(at,u)/z; y=135.-F*np.dot(at,v)/z
            tilt=.022+.239*smooth(1391.,1408.,i)+(j-.52)*.219
            tang=np.array((1.,tilt) if not n else (.083+(j-1.)*.241,1.))
            span=gain*(.722+.278*smooth(1391.,1408.,i))*(.94+.055*np.sin(j+i*2.118))
            length=(193. if not n else 38.+21.*smooth(1397.,1401.,i))*span
            # Start at the red/gold heel of the foil. The sheath can occlude
            # the metal, while the white-hot channel runs inside the prongs.
            dx0=-49. if n==0 else -24.
            born=rayloc(rec,x+tang[0]*dx0,y+tang[1]*dx0,z-.103)
            trail=rayloc(rec,x+tang[0]*length,y+tang[1]*length,z+.049*span)
            gain1=gain*(.514+.57*smooth(1396.,1408.,i))
            arcs.append((born,trail,gain1,n,j))
    sig=rigpoint(rec,'boost','Boot.R',(0.,-.112,-.068))
    cuff=rigpoint(rec,'boost','Boot.L',(0.,-.107,-.047))
    pts=np.array([a for arc in arcs for a in arc[:2]]+[sig,cuff])
    a=Gas(pts.min(0)-.203,pts.max(0)+.217,dx)
    for o,z,k,n,j in arcs:
        d=z-o;seed=44.11+9.767*n+113.324*j
        heat=.85+.316*np.cos(t*42.735+j)
        r=(.0214 if n==0 else .0154)*(.46+.54*k)
        color=([.651,.138] if not n else [.027,.165,.523])[j]
        a.ray(o,d,r*1.126,k*.781,t,seed,color,.028,bend=.008,blur=.761,turb=.389,speed=2.634,film=.939,white=.006,decay=3.724)
        a.ray(o-.009*w,d*.443,r,k*heat*1.978,t,seed+.071,.012,.412,bend=.005,blur=.514,turb=.378,speed=2.736,film=.356,white=.124,decay=1.88,curve=corona)
        a.ray(o+.038*u-.006*w,d*.233,r*1.27,k*1.13,t,seed+2.314,.196,.531,bend=.01,blur=.23,turb=.341,speed=2.4,film=.521,white=.041,decay=1.364,curve=corona)
    # Cone of hot gas around the discharge point, separated from the helmet.
    strength=.089+.362*smooth(1393.,1410.,i)
    a.ray(sig-w*.051,u*.194+v*.114,.093,strength*1.073,t,121.493,.134,.022,bend=.017,blur=.839,turb=.741,speed=.616,film=.441,white=.072,decay=.531,curve=corona)
    a.ray(cuff-.156*u-w*.074+v*.047,u*.294-v*.063,.061,strength*.991,t,41.063,.129,.119,blur=.469,turb=.543,speed=.611,film=.412,white=.028,decay=.317,curve=corona)
    return a
impact_green=spectrum_lut([(.0,.016,.282,.147),(.16,.009,.631,.224),(.31,.003,1.,.536),
             (.49,.0,1.,.468),(.67,.006,.933,.719),(.83,.043,.667,1.),(1.,.21,1.,.921)])
impact_gold=spectrum_lut([(.0,1.,.169,.0),(.18,1.,.318,.003),(.39,1.,.547,.003),(.611,1.,.861,.074),
             (.799,1.,.569,.013),(.94,1.,.202,.005),(1.,1.,.169,.0)])
def impact_frame(f,rec,dx):
    # In the overhead shot time compresses into a near standstill. The
    # leading edge travels normally, the gases continue at a lower rate.
    i=rec['source'];eye,u,v,w,F=rayframe(rec)
    anchor=rec['cast']['night']['gate']['chest_core']
    hit=rec['cast']['boost']['gate']['toe.R'] if i>=1500 else anchor
    o=rayloc(rec,hit[0]-3.2,hit[1]+.1,hit[2]-.116)
    def key(k):return control(i,k)
    t=(min(i,1508.)-1496.)/24.+max(.0,i-1508.)/164.
    green=key([(1496,.0),(1504,.0),(1505,1.94),(1506,1.72),(1507,1.14),(1510,.863),(1515,.69),(1526,.592),(1531,.797),(1545,.734)])
    gold=key([(1496,.0),(1497,.16),(1498,.767),(1499,.863),(1500,1.22),(1503,1.031),(1504,.823),(1505,.66),(1507,.276),(1511,.039),(1513,.0)])
    bounds=[o-.897,o+.926]
    jets=[]
    if gold>.01 and i>=1500.:
        ch=rec['cast']['boost']['gate']
        for j,(first,last,diam,core) in enumerate([('toe.R','Shin.R',.112,.849),
             ('Shin.R','Femur.R',.134,.751),('Cuff.R','Palm.R',.082,.671),
             ('Cuff.L','Palm.L',.086,.914),('Upper.L','Cuff.L',.093,.624),
             ('driver','Head',.053,.551),('Palm.L','Chest',.118,.374)]):
            a=ch[first];z=ch[last]
            p=rayloc(rec,a[0],a[1],a[2]-.105)
            q=rayloc(rec,z[0],z[1],z[2]-.118)
            jets.append((p,q,diam,core,j))
            for x in (p,q):bounds.extend((x-.247,x+.247))
    fogband=[]
    if i>1513.:
        spin=smooth(1513.,1545.,i)
        for j in range(9):
            # Translucent sheets behind the chips spiralling off the iris.
            d=j*.397;seed=j*15.18
            t0=4.651-.734*spin+.239*np.sin(d)
            p=rayloc(rec,95.+12.*np.sin(5.*d)-34.*spin,114.+d*7.-43.*spin,t0)
            q=rayloc(rec,78.+(j-5)*12.-54.*spin,-16.+61.*np.sin(d)+27.*(1.-spin),t0-.177)
            fogband.append((p,q,seed,j))
            bounds.extend((p-.287,p+.287,q-.287,q+.287))
    a=Gas(np.min(bounds,0),np.max(bounds,0),dx)
    if fogband:
        for p,q,seed,j in fogband:
            a.ray(p,q-p,.093+.044*np.sin(j*.94),.078*spin,t,seed,.337,.028,
                bend=.11*np.sin(j*.825),blur=.526,turb=.848,speed=.94,film=.92,
                white=.374,decay=.782,curve=impact_green,density=.493*spin)

    if gold>.01:
        for j in range(8):
            ang=j*2.4+(.216*t)
            ray=u*np.cos(ang)+v*np.sin(ang)+w*np.sin(1.443*j)*.371
            a.ray(o-w*.037,ray*(.172+.196*(j%3)*.5),.075 if j%2 else .048,gold*1.064,t,51.419+j*17,.534,.142,bend=.031*np.cos(ang),blur=.391,turb=.909,speed=1.821,film=.842,white=.103,decay=1.141,curve=impact_gold)
        for p,q,d,c,j in jets:
            a.ray(p,q-p,d,gold*c*.573,t,127.+j*19.14,.132,.343,bend=.056,blur=.963,turb=.78,speed=2.447,film=.814,white=.034,decay=.311,curve=impact_gold)
            a.ray(p+v*.044,q-p,d*.551,gold*c*1.161,t,21.34+j,.531,.184,bend=-.077,blur=.483,turb=.832,speed=1.866,film=.973,white=.069,decay=.333,curve=impact_gold)
    if green>.01:
        span=key([(1504,.0),(1505,.718),(1506,1.),(1508,.739),(1513,.819),(1545,1.)])
        for j in range(19):
            ang=j*2.398+.113
            plume=u*np.cos(ang)+v*np.sin(ang)+w*(.52*np.sin(j*1.611)-.143)
            L=(.117+.363*(.5+.5*np.sin(j*3.401+.937)))*span
            r=.046+.058*(np.sin(j*1.03)**2)
            a.ray(o+.034*plume,plume*L,r,green*(.271+.483*np.cos(j*.719)**2),
                  t-.228,j*12.28+2.117,.783-.089*(j%4),-.31,blur=.68,
                  bend=.096*np.cos(ang*2.),turb=1.142,speed=1.623,film=.77,white=.072,
                  decay=1.183,curve=impact_green,density=.346)
        a.ray(o-w*.177-v*.043,u*.083+v*.084+w*.429,.174,green*.761,t,3.314,.662,.029,blur=.816,turb=.741,speed=1.496,film=.511,white=.161,decay=.109,curve=impact_green)
        # Thin horizontal jet along the contacted plate, in front of the foot.
        for direction in [.0,np.pi]:
            a.ray(o-w*.056,(np.cos(direction)*u+.06*v)*.594,.051,green*1.39,t,8.43+direction,.579,-.136,blur=.847,turb=.518,speed=1.35,film=.65,white=.21,decay=2.745,curve=impact_green)
        for j in range(13):
            d=j*2.419+.24
            q=o+(.34+span*.214)*(np.cos(d)*u+np.sin(d)*v+.311*w)
            a.puff(q,(.169,.151,.196),.146*green,t*2.89,19.913+j*14.,.0)
    return a

shadowflame=spectrum_lut([(.0,.382,.013,1.),(.138,.156,.008,.983),(.31,.071,.004,.974),(.47,.224,.011,1.),
                          (.59,.64,.026,.998),(.69,1.,.097,.713),(.81,.972,.353,.997),(.919,.437,.047,1.),(1.,.382,.013,1.)])
def seven_frame(f,rec,dx):
    i=rec['source']
    def key(k):return control(i,k)
    t=(i-1546.)/24.;cam,u,v,w,F=rayframe(rec)
    column=key([(1546,.77),(1547,.49),(1548,.971),(1550,1.),(1554,.961),(1558,.923),(1565,.696),(1573,.561),(1581,.23),(1586,.146),(1590,.0)])
    skin=key([(1559,.0),(1566,.36),(1575,.761),(1593,.511),(1601,.748),(1618,.996),(1633,1.164),(1642,1.341),(1649,1.846),(1655,1.473),(1659,.0)])
    burst=key([(1641,.0),(1646,.3),(1650,.617),(1654,1.319),(1658,1.292),(1660,1.04),(1668,.977),
         (1673,.81),(1681,.621),(1687,.513),(1698,.284),(1706,.149),(1712,.06),(1722,.0)])
    # Measure the projected shock behind the near performer. The atmospheric
    # front is an expanding shell in 3D, elongated in its slipstream.
    cx,cy,radius=clock(i,[
        (1642,224.,221.,10.),(1652,223.,226.,24.),(1657,222.,229.,31.),
        (1659,221.,230.,37.),(1664,222.,226.,48.),(1674,221.,223.,68.),(1689,219.,219.,94.),
        (1707,213.,201.,121.),(1722,212.,178.,143.)])
    growing=smooth(1673.,1711.,i)
    beams=[]
    def add(p,q,r,g,phi,col=shadowflame,spread=.169,twist=.0,vel=.389,turb=1.,white=.021,blur=.737,decay=.714,thick=.078):
        if g>.0075:beams.append((p,q,r,g,phi,col,spread,twist,vel,turb,white,blur,decay,thick))
    if column>.01:
        y=209.+73.*smooth(1547.,1549.,i)
        p=rayloc(rec,234.5,-9.,9.854)
        q=rayloc(rec,230.5,y,9.419)
        add(p,q,.175+.196*column,.883*column,.319,impact_gold,.262,.071,5.61,.794,.161,.953,.166,.0321)
        add(p-u*.129+w*.177,q+u*.119,.241*column,.541*column,.211,impact_gold,.463,-.116,2.803,1.14,.068,.844,.351,.024)
        if i>1547:
            foot=rayloc(rec,234.,266.,9.487)
            for s in [-1.,1.]:
                gain=smooth(1578.,1552.,i)
                add(foot,foot+(s*1.83*u-.215*w+.433*v),.516,.64*gain,.519,impact_gold,.132,.17*s,2.917,1.,.713,.639,1.71,.147)
    # Edge discharges are measured from the deformed monster rather than
    # projected onto a still figure. The hand remains visible until burnout.
    if skin>.006:
        A=rec['cast']['night']['world']
        for n,(first,end,diam) in enumerate([('Chest','Head',.246),('Upper.R','Palm.R',.12),
              ('Upper.L','Palm.L',.154),('Pelvis','Chest',.291),('Boot.R','Shin.R',.147),
              ('Shin.R','Femur.R',.147),('Boot.L','Shin.L',.139),('Shin.L','Femur.L',.17)]):
            p=np.array(A[first])-w*.063;q=np.array(A[end])-w*.051
            add(p,q,.87*diam,skin*.639,.304+.178*sin(n*13.),shadowflame,.27,-.036,.741,.981,.049,.966,.341,.158)
            add((p+q)*.5-u*.061,q+v*(.253+.154*cos(t+n*.817)),.873*diam,skin*.614,.132+.047*n,shadowflame,.11,.052,.69,1.18,.027,.523,1.426,.067)
        for n in range(5):
            a=np.array(A['Chest'])+u*cos(n*2.39996)*.18-w*.179
            b=a+v*(.479+.288*sin(1.41*n))+(.057+.173*cos(t*1.37+n*.413))*u
            add(a,b,.151,skin*.7,.674-.097*n,shadowflame,.104,.15*sin(3.*t+n),.824,1.18,.071,.911,1.22,.086)
    # The last two whorls escape the collapsed shell, then the brighter one
    # bends back in the wind and is absorbed by the opening in the clouds.
    ember=key([(1662,.0),(1677,.27),(1689,.763),(1698,.729),(1707,.496),(1716,.279),(1724,.067),(1732,.0)])
    if ember>.002:
        stream_x,stream_y=clock(i,[(1662,208.,216.),(1675,202.,193.),(1684,179.,164.),(1696,162.,139.),(1707,151.,127.),(1719,131.,116.),(1730,114.,97.)])
        for n in range(4):
            p=rayloc(rec,stream_x+sin(2.86*n+t)*12.6,stream_y+n*5.,10.914+n*.239)
            q=p+.414*u-.873*v+w*.115+sin(n+t*1.399)*u*.471
            add(p,q,.381,ember*1.419,.571+n*.023,shadowflame,-.193,.18*math.cos(t*2.+n),-.45,1.31,.043,.529,1.62,.087)
    ascend=key([(1689,.0),(1705,.18),(1718,.34),(1730,.419),(1737,.57),(1744,.73),(1749,.546),(1755,.324),(1757,.118)])
    if ascend>.005:
        sx,sy,a=clock(i,[(1689,231.,197.,21.),(1704,256.,176.,21.),(1717,281.,164.,17.),
                    (1725,282.,152.,13.1),(1730,279.,143.,11.),(1739,265.,139.,9.1),(1744,252.,134.,8.),
                    (1749,239.,128.,6.7),(1754,227.,118.,5.13),(1757,219.,103.,3.72)])
        for n in range(6):
            angle=n*2.3999+t*1.136
            p=rayloc(rec,sx+sin(angle)*a*.714,sy+cos(angle)*a*.461,11.879+n*.076)
            q=p+u*(.146*sin(n)+.076*a)+v*(.216*cos(2*n)-.046*a)
            add(p,q,.0318*a,ascend*1.514,.41+.064*n,shadowflame,-.163,.11*cos(2*t+n),-.836,1.37,.083,.761,1.816,.031)
    # Vortex knots of the shear layer survive the main blast for another
    # second. The stagger, radius, and axial expansion move continuously.
    late=key([(1660,.0),(1670,.447),(1679,.892),(1686,1.197),(1693,1.314),
              (1702,1.18),(1711,.374),(1723,.061),(1734,.0)])
    if late>.001:
        bright=smooth(1660.,1692.,i)
        for j,(x0,y0,d,phi,seed,m0) in enumerate([(211.,236.,8.,.724,1.,1.33),
            (195.,216.,9.,.724,4.,1.141),(243.,235.,8.,.618,3.,1.11),
            (191.,177.,7.4,.701,.7,1.451),(262.,215.,7.,.654,.47,.836),
            (291.,244.,4.,.518,1.741,.643),(284.,171.,5.,.451,3.47,.691),
            (241.,164.,4.,.312,2.33,.446),(153.,242.,5.,.511,6.77,.803),
            (312.,253.,3.,.786,4.26,1.),(199.,141.,5.,.361,4.119,.764)]):
            w0=smooth(1661.+.84*j,1680.+.61*j,i)+.49*smooth(1682.,1715.,i)
            a=215.+(x0-215.)*w0+sin(t*1.65+seed)*7.*w0
            b=222.+(y0-222.)*w0+cos(t*1.78-seed)*6.42*w0
            a-=smooth(1683.,1709.,i)*6.91
            b-=smooth(1695.,1726.,i)*22.13
            for n in range(3):
                h=seed+n*2.39+t*1.78
                side=sin(h);alt=cos(h)
                mag=(.77+.23*cos(3.31*t+seed))
                p=rayloc(rec,a+d*.513*side,b+d*.55*alt,10.398+cos(h+n)*.372)
                q=rayloc(rec,a+d*2.*alt+3.9,b-d*2.41*side-6.,10.369+.298*sin(h-n))
                add(p,q,d*.02731,late*mag*m0*2.737,phi+.031*n,shadowflame,-.144,.141*side,.557,1.31,.113,.471,2.41,.123)
    center=rayloc(rec,cx,cy,11.533)
    R=radius*11.533/F
    if burst>.001:
        span=np.array([1.13,.507,1.14])*R
        lo=center-span;hi=center+span
    else:
        lo=np.array([np.inf]*3);hi=-lo
    for j,(p,q,r,g,phi,col,spread,twist,*_) in enumerate(beams):
        pad=r*1.357+abs(twist)+.054
        lo=np.minimum(lo,np.minimum(p,q)-pad)
        hi=np.maximum(hi,np.maximum(p,q)+pad)
    if not np.isfinite(lo[0]):return Gas([0,0,0],[.1,.1,.1],dx)
    dx=dx*(.574+.426*smooth(1.,2.88,R)) if i>1630. else dx*(.574+.426*column)
    # A fixed voxel pitch during the rapid growth phase prevents aliasing
    # of the luminous sheets. Maintain sub-pixel voxels in the disappearing tail.
    if 1644.<=i and burst>.001:dx=max(dx*.806,R/117.)
    elif i>1721.:dx=max(dx*.539,.01541-.00483*smooth(1722.,1737.,i))
    lo[2]=max(.001,lo[2])
    gas=Gas(lo,hi,dx)
    for j,(p,q,r,g,phi,col,spread,twist,vel,turb,white,blur,decay,thick) in enumerate(beams):
        # Geometry-stable seed: emitting banks turn on independently.
        seed=7.217+phi*114.531+2.71*vel+17.34*blur
        gas.ray(p,q-p,r,g,t,seed,phi,spread,twist,blur,turb,vel,.893,white,decay,col,.739,thick)
    if burst>.001:blast16(gas,center,R,t,i,burst,growing)
    return gas
def blast16(a,o,r,t,i,power,age):
    # Evolving detonation, with a hot compressed surface and pockets of
    # advected, slower emission in the rarefaction behind it. The billow
    # axis is the tunnel axis. Only the back half survives behind the rider.
    speed=(i-1654.)/24.
    fade=1.-smooth(1661.,1689.,i)
    open0=smooth(1654.,1685.,i)
    step=a.step
    # Integrate in slabs. Noise coordinates advect with the decompression.
    unit0=.861*r+.19
    for section in range(0,a.size[0],18):
        start=a.lo.astype(float)*step
        start[0]+=section*step
        end=(a.lo+a.size).astype(float)*step
        end[0]=min(end[0],start[0]+17.8*step)
        bounds,x,y,z=a.box(start+step*.23,end-step*.08)
        x=(x-o[0])/r;y=(y-o[1])/(r*.376);z=(z-o[2])/r
        raw=np.square(x)+np.square(y)+np.square(z/.979)
        take=raw<1.256
        if not np.any(take):continue
        inside=np.sqrt(raw[take])
        j,k,l=np.where(take)
        xx=x.ravel()[j];yy=y.ravel()[k];zz=z.ravel()[l]
        p=xx*3.56+.52*speed;q=yy*3.56-.327*speed;w=zz*3.56-.94*speed
        swirl=noise(p,q,w)
        fan=noise(p*1.181-5.4,w*1.36-1.,q*.91+11.)
        m=noise(2.72*p+swirl*.792,2.72*q+fan*.63,2.72*w-.371*speed)
        gr=noise(6.64*p-.51*m,6.64*q-.67*swirl,6.64*w+.49*fan)
        gy=noise(14.12*q+.97*m,14.12*w+.719*swirl,14.12*p+.964*fan)
        small=noise(23.3*p+gr*.39,23.3*q,23.3*w)
        n=.16*swirl+.43*fan+.26*m+.21*gr+.162*gy+.107*small
        turbulence=clamp(.307+.341*m+.173*gr+.268*gy+.217*small)
        dist=inside+.057*n+.193*age*(.8*m+.41*swirl+.38*gr)
        radius=.768+.087*open0
        edge=np.exp(-np.square((dist-radius)*13.4))
        shell=np.exp(-np.square((dist-radius)*5.4))
        # Filament density is positively skewed, fractured on two length scales.
        veil=np.exp(-np.square((.42*swirl-.37*fan+.241*m+.193*gr-.27*inside)*5.1))
        curtain=smooth(1.113,.91,inside)*smooth(.922,.42,dist)
        hot=np.exp(-np.square(dist/(.36+.105*open0)))
        err=clamp(.449+.411*swirl+.412*m+.133*gr)
        thin=.062+.394*veil+(.027+.91*turbulence**2)*(.327+2.43*err**2)
        detail=clamp(.425+.671*n+.382*gy)
        curve=xx+.11*yy+.21*sin(t*1.4)
        fragment=np.exp(-np.square((.16+curve-.314*fan+.147*swirl-.211*gr)*6.164))
        shellmix=(edge*.235+shell*.177)*(.16+1.674*thin)*(.047+.91*detail)
        cloud=(.168+.411*fade)*thin*(.243+.93*detail)*curtain
        white=(.441*fade+.102)*hot*(.334+thin)*(.273+.66*detail)
        spray=.861*(.46+1.08*age)*fragment*(.217+.6*detail)*turbulence*curtain
        gain=power*(.747+.116*fade)*smooth(1.107,.963,inside)/max(.86,r*.473)
        ice=(.08+.82*clamp(.441+.639*n))*(.046*shellmix+.219*cloud+.68*white+.36*spray)
        magenta=clamp(.403+.241*fan+.185*gr-.216*zz+.287*fade-.352*age)
        blue=(.073+.882*clamp(.672+.493*gy))*(shellmix+.21*cloud+.037*spray)
        red=(1.327*cloud+.873*spray+.649*shellmix)*magenta
        phase=.024+.286*clamp(.64+n)+1.43*clamp(.475*swirl+.31*fan+.336*gr+.49*detail)**2.941
        gain*=.634*(1.-open0)+(.163+phase)*open0
        red*=.981-.569*open0
        white*=.998-.614*open0
        d=.106*(.417+.83*detail)*(curtain+.11*edge)*(1.-age)
        for grid,values in [(a.red,gain*(.104*blue+1.04*red+1.217*white+.434*ice)),
                  (a.green,gain*(.009*blue+.022*red+.258*white+.28*ice)),
                  (a.blue,gain*(1.26*blue+.858*red+.277*cloud+1.33*white+.641*ice)),(a.d,d)]:
            grid[bounds][take]+=values
