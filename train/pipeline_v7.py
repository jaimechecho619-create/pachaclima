"""Downscaling GFS-WRF V6: V5.1 + mejoras opcionales (sin día del año, U-Nets extra, guardado para producto).
Basado en pipeline.py V5.1. Cambios marcados con # V6."""
import argparse, io, zipfile, random, hashlib, json, os, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
DEN=np.array([25.360,2.0652,2.6776,2.0876])
SIN_DIA=False  # V6: si True, se anulan las features de día del año (fuera de rango en el test)
VARS=['RH','T','U','V']; HS=list(range(0,24,3))
def construir_contexto_temporal(fechas):

    fechas = pd.DatetimeIndex(fechas)

    n = len(fechas)

    indices_actuales = np.arange(n)

    contexto = {}

    for lag in [1, 2, 6]:

        fechas_objetivo = (
            fechas - pd.Timedelta(hours=lag)
        )

        indices = fechas.get_indexer(

            fechas_objetivo,

            method="pad",

            tolerance=pd.Timedelta(hours=2)
        )

        faltante = indices == -1

        # Si no encontramos un rezago razonable,
        # repetimos la observación actual.
        indices[faltante] = (
            indices_actuales[faltante]
        )

        edad = (

            fechas - fechas[indices]

        ).total_seconds().to_numpy() / 3600

        contexto[f"lag{lag}"] = indices

        contexto[f"edad{lag}"] = (
            edad.astype(np.float32)
        )

        contexto[f"faltante{lag}"] = (
            faltante.astype(np.float32)
        )

    # Observación correspondiente a las 00 UTC
    medianoche = fechas.normalize()

    indices_00 = fechas.get_indexer(
        medianoche
    )

    faltante_00 = indices_00 == -1

    indices_00[faltante_00] = (
        indices_actuales[faltante_00]
    )

    contexto["idx00"] = indices_00

    contexto["faltante00"] = (
        faltante_00.astype(np.float32)
    )

    return contexto


class WeatherDatasetV2(Dataset):

    def __init__(

        self,

        X_local,
        X_regional,
        fechas,

        clima_local,
        clima_regional,
        clima_wrf,

        topografia,

        indices=None,
        Y=None

    ):

        self.X_local = X_local
        self.X_regional = X_regional

        self.fechas = pd.DatetimeIndex(fechas)

        self.horas = (
            self.fechas.hour.to_numpy()
        )

        self.clima_local = clima_local

        self.clima_regional = clima_regional

        self.clima_wrf = clima_wrf

        self.topografia = topografia

        self.Y = Y

        self.contexto = (
            construir_contexto_temporal(
                self.fechas
            )
        )

        self.indices = (

            np.arange(len(X_local))

            if indices is None

            else np.asarray(indices)
        )

        self.media_local = None
        self.std_local = None

        self.media_regional = None
        self.std_regional = None

    def __len__(self):

        return len(self.indices)

    def construir_features(self, i):

        h = self.horas[i]

        ctx = self.contexto

        # ===================================
        # METEOROLOGÍA LOCAL
        # ===================================

        actual = self.X_local[i]

        lag1 = self.X_local[ctx["lag1"][i]]
        lag2 = self.X_local[ctx["lag2"][i]]
        lag6 = self.X_local[ctx["lag6"][i]]

        gfs00 = self.X_local[ctx["idx00"][i]]

        anomalia = (
            actual - self.clima_local[h]
        )

        cambio00 = actual - gfs00

        cambio1 = actual - lag1
        cambio2 = actual - lag2

        climatologia = self.clima_wrf[h]

        # ===================================
        # CARACTERÍSTICAS DEL VIENTO
        # ===================================

        u = actual[:, :, 2]
        v = actual[:, :, 3]

        velocidad = np.sqrt(
            u**2 + v**2
        )

        direccion_u = u / (velocidad + 1e-6)

        direccion_v = v / (velocidad + 1e-6)

        # Interacción viento-relieve
        flujo_gradiente = (

            u * grad_este +
            v * grad_norte
        )

        flujo_perpendicular = (

            -u * grad_norte +
             v * grad_este
        )

        viento = np.stack([

            velocidad,

            direccion_u,
            direccion_v,

            flujo_gradiente,
            flujo_perpendicular

        ], axis=-1)

        # ===================================
        # INFORMACIÓN TEMPORAL
        # ===================================

        dia = self.fechas[i].dayofyear

        temporal = np.array([

            h / 23,

            np.sin(2*np.pi*h/24),

            np.cos(2*np.pi*h/24),

            float(h == 0),

            0. if SIN_DIA else np.sin(2*np.pi*dia/366),  # V6

            0. if SIN_DIA else np.cos(2*np.pi*dia/366),  # V6

            ctx["edad1"][i],
            ctx["edad2"][i],
            ctx["edad6"][i],

            ctx["faltante1"][i],
            ctx["faltante2"][i],
            ctx["faltante6"][i],

            ctx["faltante00"][i]

        ], dtype=np.float32)

        temporal = np.broadcast_to(

            temporal,

            (70, 35, len(temporal))
        )

        # ===================================
        # CONCATENACIÓN LOCAL
        # ===================================

        local = np.concatenate([

            actual,           # 4
            lag1,             # 4
            lag2,             # 4
            lag6,             # 4

            gfs00,            # 4
            anomalia,         # 4
            cambio00,         # 4
            cambio1,          # 4
            cambio2,          # 4

            climatologia,     # 4

            self.topografia,  # 16

            viento,           # 5

            temporal          # 13

        ], axis=-1)

        # ===================================
        # CONTEXTO REGIONAL GFS
        # ===================================

        reg_actual = self.X_regional[i]

        reg_lag1 = (
            self.X_regional[ctx["lag1"][i]]
        )

        reg_lag2 = (
            self.X_regional[ctx["lag2"][i]]
        )

        reg_lag6 = (
            self.X_regional[ctx["lag6"][i]]
        )

        reg_00 = (
            self.X_regional[ctx["idx00"][i]]
        )

        reg_anomalia = (

            reg_actual -
            self.clima_regional[h]
        )

        regional = np.concatenate([

            reg_actual,

            reg_lag1,
            reg_lag2,
            reg_lag6,

            reg_00,
            reg_anomalia,

            reg_actual - reg_00

        ], axis=-1)

        return (

            local.astype(np.float32),

            regional.astype(np.float32)
        )

    def __getitem__(self, posicion):

        i = self.indices[posicion]

        h = self.horas[i]

        local, regional = (
            self.construir_features(i)
        )

        if self.media_local is not None:

            local = (

                local - self.media_local

            ) / self.std_local

            regional = (

                regional - self.media_regional

            ) / self.std_regional

        # ===================================
        # BASELINE METEOROLÓGICO
        # ===================================

        baseline = self.clima_wrf[h].copy()

        # RH: GFS interpolado
        baseline[:, :, 0] = (
            self.X_local[i, :, :, 0]
        )

        # Régimen especial para el viento
        if h == 0:

            baseline[:, :, 2:4] = (
                self.X_local[i, :, :, 2:4]
            )

        local = torch.from_numpy(

            local.transpose(2, 0, 1).copy()
        )

        regional = torch.from_numpy(

            regional.transpose(2, 0, 1).copy()
        )

        baseline = torch.from_numpy(

            baseline.transpose(2, 0, 1).copy()
        )

        hora = torch.tensor(
            h,
            dtype=torch.long
        )

        if self.Y is None:

            return local, regional, baseline, hora

        objetivo = torch.from_numpy(

            self.Y[i].transpose(2, 0, 1).copy()
        )

        return (

            local,

            regional,

            baseline,

            hora,

            objetivo
        )


def calcular_normalizacion(dataset):

    ejemplo_l, ejemplo_r = (
        dataset.construir_features(
            dataset.indices[0]
        )
    )

    suma_l = np.zeros(
        ejemplo_l.shape[-1],
        dtype=np.float64
    )

    suma2_l = np.zeros_like(suma_l)

    suma_r = np.zeros(
        ejemplo_r.shape[-1],
        dtype=np.float64
    )

    suma2_r = np.zeros_like(suma_r)

    n_l = 0
    n_r = 0

    for i in dataset.indices:

        local, regional = (
            dataset.construir_features(i)
        )

        local = local.reshape(
            -1, local.shape[-1]
        ).astype(np.float64)

        regional = regional.reshape(
            -1, regional.shape[-1]
        ).astype(np.float64)

        suma_l += local.sum(axis=0)

        suma2_l += (
            local**2
        ).sum(axis=0)

        suma_r += regional.sum(axis=0)

        suma2_r += (
            regional**2
        ).sum(axis=0)

        n_l += len(local)

        n_r += len(regional)

    media_l = suma_l / n_l
    media_r = suma_r / n_r

    std_l = np.sqrt(

        np.maximum(

            suma2_l/n_l - media_l**2,

            1e-6
        )
    )

    std_r = np.sqrt(

        np.maximum(

            suma2_r/n_r - media_r**2,

            1e-6
        )
    )

    # Evitar amplificar indicadores constantes
    std_l = np.where(std_l < 1e-3, 1.0, std_l)
    std_r = np.where(std_r < 1e-3, 1.0, std_r)

    return (

        media_l.astype(np.float32),

        std_l.astype(np.float32),

        media_r.astype(np.float32),

        std_r.astype(np.float32)
    )



class ResidualBlockV2(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        dilation=1,
        dropout=None
    ):

        super().__init__()
        if dropout is None: dropout = DROPOUT  # V7e

        self.layers = nn.Sequential(

            nn.Conv2d(

                in_channels,

                out_channels,

                kernel_size=3,

                padding=dilation,

                dilation=dilation,

                padding_mode="replicate"
            ),

            nn.GroupNorm(
                8, out_channels
            ),

            nn.SiLU(),

            nn.Dropout2d(dropout),

            nn.Conv2d(

                out_channels,

                out_channels,

                kernel_size=3,

                padding=1,

                padding_mode="replicate"
            ),

            nn.GroupNorm(
                8, out_channels
            )
        )

        self.shortcut = (

            nn.Identity()

            if in_channels == out_channels

            else nn.Conv2d(

                in_channels,
                out_channels,

                kernel_size=1
            )
        )

        self.act = nn.SiLU()

    def forward(self, x):

        return self.act(

            self.layers(x) +
            self.shortcut(x)
        )


class WeatherUNetV2(nn.Module):

    def __init__(

        self,

        local_channels,

        regional_channels,

        sampling_grid
    ):

        super().__init__()

        self.register_buffer(

            "sampling_grid",

            sampling_grid
        )

        # ====================================
        # ENCODER REGIONAL
        # ====================================

        self.regional_encoder = nn.Sequential(

            ResidualBlockV2(
                regional_channels, 32
            ),

            ResidualBlockV2(
                32, 48,
                dilation=2
            ),

            ResidualBlockV2(
                48, 48,
                dilation=3
            )
        )

        self.regional_global = nn.Sequential(

            nn.AdaptiveAvgPool2d((3, 3)),

            nn.Flatten(),

            nn.Linear(48*3*3, 64),

            nn.SiLU(),

            nn.Linear(64, 32)
        )

        # ====================================
        # ENCODER LOCAL
        # ====================================

        self.local_encoder = ResidualBlockV2(

            local_channels,

            48
        )

        self.fusion = ResidualBlockV2(

            48 + 48 + 32,

            64
        )

        self.pool = nn.MaxPool2d(2)

        self.enc2 = ResidualBlockV2(
            64, 96
        )

        self.bottleneck = nn.Sequential(

            ResidualBlockV2(
                96, 128
            ),

            ResidualBlockV2(
                128, 128,
                dilation=2
            )
        )

        # ====================================
        # DECODER HUMEDAD Y TEMPERATURA
        # ====================================

        self.thermal_dec2 = ResidualBlockV2(

            128 + 96,

            64
        )

        self.thermal_dec1 = ResidualBlockV2(

            64 + 64,

            32
        )

        self.thermal_head = nn.Conv2d(

            32, 2,

            kernel_size=1
        )

        # ====================================
        # DECODER ESPECIALIZADO EN VIENTO
        # ====================================

        self.wind_dec2 = ResidualBlockV2(

            128 + 96,

            96
        )

        self.wind_dec1 = ResidualBlockV2(

            96 + 64,

            64
        )

        self.wind_refine = nn.Sequential(

            ResidualBlockV2(

                64, 64,

                dilation=2
            ),

            ResidualBlockV2(

                64, 64,

                dilation=1
            )
        )

        self.wind_head = nn.Conv2d(

            64, 2,

            kernel_size=1
        )

        # Corrección específica a las 00 UTC
        self.wind_head_00 = nn.Conv2d(

            64, 2,

            kernel_size=1
        )

        # Comenzar desde el baseline
        for head in [

            self.thermal_head,

            self.wind_head,

            self.wind_head_00

        ]:

            nn.init.zeros_(head.weight)

            nn.init.zeros_(head.bias)

    def upsample(self, x, referencia):

        return F.interpolate(

            x,

            size=referencia.shape[-2:],

            mode="bilinear",

            align_corners=False
        )

    def forward(self, local, regional, hora):

        # ====================================
        # CONTEXTO REGIONAL
        # ====================================

        r = self.regional_encoder(
            regional
        )

        # Contexto global del dominio GFS
        global_r = self.regional_global(r)

        global_r = global_r[:, :, None, None]

        global_r = global_r.expand(

            -1, -1, 70, 35
        )

        # Características regionales alineadas
        grid = self.sampling_grid.expand(

            len(local), -1, -1, -1
        )

        regional_alineado = F.grid_sample(

            r,

            grid,

            mode="bilinear",

            padding_mode="border",

            align_corners=True
        )

        # ====================================
        # ENCODER LOCAL + FUSIÓN
        # ====================================

        l = self.local_encoder(local)

        e1 = self.fusion(

            torch.cat([

                l,

                regional_alineado,

                global_r

            ], dim=1)
        )

        e2 = self.enc2(

            self.pool(e1)
        )

        b = self.bottleneck(

            self.pool(e2)
        )

        # ====================================
        # DECODER TÉRMICO
        # ====================================

        t2 = self.thermal_dec2(

            torch.cat([

                self.upsample(b, e2),

                e2

            ], dim=1)
        )

        t1 = self.thermal_dec1(

            torch.cat([

                self.upsample(t2, e1),

                e1

            ], dim=1)
        )

        thermal = self.thermal_head(t1)

        # ====================================
        # DECODER VIENTO
        # ====================================

        w2 = self.wind_dec2(

            torch.cat([

                self.upsample(b, e2),

                e2

            ], dim=1)
        )

        w1 = self.wind_dec1(

            torch.cat([

                self.upsample(w2, e1),

                e1

            ], dim=1)
        )

        w1 = self.wind_refine(w1)

        viento_general = self.wind_head(w1)

        viento_00 = self.wind_head_00(w1)

        # ====================================
        # TRATAMIENTO POR RÉGIMEN
        # ====================================

        mascara_00 = (

            hora == 0

        ).view(-1, 1, 1, 1)

        viento = torch.where(

            mascara_00,

            viento_00,

            viento_general
        )

        return torch.cat([

            thermal,

            viento

        ], dim=1)


VARIANTS=[('UNet_A',42,1.,None),('UNet_B',123,4.,45.),('UNet_C',731,2.,90.)]
EXTRA_VARIANTS=[('UNet_D',2024,3.,60.),('UNet_E',7,4.,30.)]  # V6
V7_SETS={'a':[('UNet_F',11,1.,None),('UNet_G',222,4.,45.),('UNet_H',3333,2.,90.),('UNet_I',44,3.,60.),('UNet_J',555,4.,30.)],
         'b':[('UNet_K',66,1.,None),('UNet_L',777,3.,45.),('UNet_M',8888,2.,75.),('UNet_N',99,4.,60.),('UNet_O',1010,2.,30.)],
         'c':[('UNet_P',1212,1.,None),('UNet_Q',2323,2.,90.),('UNet_R',3434,3.,60.),('UNet_S',4545,2.,75.),('UNet_T',5656,1.,None)],
         'd':[('UNet_U',6767,2.,None),('UNet_W',7878,3.,90.),('UNet_X',8989,2.,60.),('UNet_Y',9090,4.,75.),('UNet_Z',1313,1.,None)],
         'e':[('UNet_a',2121,1.,None),('UNet_b',3232,2.,90.),('UNet_c',4343,3.,60.),('UNet_d',5454,2.,75.),('UNet_e',6565,1.,None)],
         'f':[('UNet_f',7676,2.,None),('UNet_g',8787,3.,90.),('UNet_h',9898,2.,60.),('UNet_i',1919,4.,75.),('UNet_j',2828,1.,None)],
         'g':[('UNet_k',3131,1.,None),('UNet_l',4141,2.,90.),('UNet_m',5151,3.,60.),('UNet_n',6161,2.,75.),('UNet_o',7171,1.,None)],
         'h':[('UNet_p',8181,2.,None),('UNet_q',9191,3.,90.),('UNet_r',1717,2.,60.),('UNet_s',2727,4.,75.),('UNet_t',3737,1.,None)],
         'i':[('UNet_ia',4242,1.,None),('UNet_ib',5252,2.,90.),('UNet_ic',6262,3.,60.),('UNet_id',7272,2.,75.),('UNet_ie',8282,1.,None)],
         'j':[('UNet_ja',9292,2.,None),('UNet_jb',1414,3.,90.),('UNet_jc',2424,2.,60.),('UNet_jd',3434,4.,75.),('UNet_je',4545,1.,None)]}  # V7
LOSS='metric'  # V7
DROPOUT=0.05  # V7e
FOLDS=[('Mayo','2024-05-01','2024-05-01','2024-05-15'),('Junio_inicial','2024-06-01','2024-06-01','2024-06-15'),('Junio_final','2024-06-17','2024-06-24','2024-07-01')]
NAMES=[v[0] for v in VARIANTS]+['Ridge_EOF']
def utc(s): return pd.Timestamp(s,tz='UTC')
def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); os.replace(tmp,path)
def load_data(path):
    with zipfile.ZipFile(path) as z:
        def get(n):
            with np.load(io.BytesIO(z.read(n+'.npz'))) as f: return {k:f[k] for k in f.files}
        a,b,s=get('train'),get('test'),get('static'); sub=pd.read_csv(z.open('sample_submission.csv'),dtype={'id':str})
    t=pd.DatetimeIndex(pd.to_datetime(a['times'],format='%Y%m%d%H',utc=True)); tt=pd.DatetimeIndex(pd.to_datetime(b['times'],format='%Y%m%d%H',utc=True))
    assert t.is_unique and t.is_monotonic_increasing and tt.is_unique and tt.is_monotonic_increasing
    assert list(s['vars'])==VARS and np.isfinite(a['Y']).all()
    return a['X'],a['Y'],t,b['X'],tt,s,sub

def interp(x,s):
    la,lo=s['gfs_lats'],s['gfs_lons']; iy,ix=np.argsort(la),np.argsort(lo)
    yy,xx=np.meshgrid(s['wrf_lats'],s['wrf_lons'],indexing='ij'); p=np.stack([yy.ravel(),xx.ravel()],1)
    return np.stack([RegularGridInterpolator((la[iy],lo[ix]),a[iy][:,ix],bounds_error=True)(p).reshape(70,35,4) for a in x]).astype(np.float32)
def topo_grid(s):
    global grad_norte,grad_este
    dem=s['dem'].astype(np.float32); grad_norte,grad_este=np.gradient(dem,3000,3000)
    yy,xx=np.meshgrid(s['wrf_lats'],s['wrf_lons'],indexing='ij'); theta=np.arctan2(grad_este,grad_norte)
    f=[dem,grad_norte,grad_este,np.sqrt(grad_norte**2+grad_este**2),np.sin(theta),np.cos(theta),yy,xx]
    for n in (3,5,9,15):
        m=uniform_filter(dem,size=n); f.extend([dem-m,np.sqrt(np.maximum(uniform_filter(dem**2,size=n)-m*m,0))])
    gx=2*(xx-s['gfs_lons'][0])/(s['gfs_lons'][-1]-s['gfs_lons'][0])-1
    gy=2*(yy-s['gfs_lats'][0])/(s['gfs_lats'][-1]-s['gfs_lats'][0])-1
    return np.stack(f,-1).astype(np.float32),torch.from_numpy(np.stack([gx,gy],-1).astype(np.float32))[None]
def clip(p):
    p=np.asarray(p,dtype=np.float32).copy(); p[...,0]=np.clip(p[...,0],0,100); assert np.isfinite(p).all(); return p
def metrics(name,p,y):
    assert p.shape==y.shape
    r=np.sqrt(np.mean((p.astype(np.float64)-y)**2,axis=(0,1,2)))
    return dict(Modelo=name,**dict(zip(VARS,r)),Score=1-np.mean(r/DEN))
def climate(x,t,mask):
    return np.stack([x[mask&(t.hour==h)].mean(0) for h in range(24)]).astype(np.float32)

class Data:
    def __init__(self,path):
        self.x,self.y,self.t,self.xt,self.tt,self.s,self.sub=load_data(path)
        self.l=interp(self.x,self.s); self.lt=interp(self.xt,self.s); self.top,self.grid=topo_grid(self.s)
        self.h=self.t.hour.to_numpy(); self.ht=self.tt.hour.to_numpy(); self.it=np.flatnonzero(self.ht%3==0)
        assert len(self.it)==264
        self.reg=context(self.x,self.t); self.regt=context(self.xt,self.tt)
    def datasets(self,mask,ind,test=False,smoke=False):
        cl=climate(self.l,self.t,mask); cr=climate(self.x,self.t,mask); cy=climate(self.y,self.t,mask)
        tr=np.flatnonzero(mask)
        if smoke: tr=tr[:48]
        a=WeatherDatasetV2(self.l,self.x,self.t,cl,cr,cy,self.top,indices=tr,Y=self.y)
        b=WeatherDatasetV2(self.lt if test else self.l,self.xt if test else self.x,self.tt if test else self.t,cl,cr,cy,self.top,indices=ind,Y=None if test else self.y)
        norm=calcular_normalizacion(a)
        for ds in (a,b): ds.media_local,ds.std_local,ds.media_regional,ds.std_regional=norm
        return a,b,dict(clima_local=cl,clima_regional=cr,clima_wrf=cy,media_local=norm[0],std_local=norm[1],media_regional=norm[2],std_regional=norm[3])

def context(x,t):
    c=construir_contexto_temporal(t); a=x.reshape(len(x),-1); b=x[c['idx00']].reshape(len(x),-1); d=x[c['lag1']].reshape(len(x),-1); e=x[c['lag6']].reshape(len(x),-1)
    return np.concatenate([a,b,d,e,a-b,a-e],1).astype(np.float32)
def recency(t,half):
    if half is None:return np.ones(len(t))
    return np.exp2(-(t.max()-t).total_seconds().to_numpy()/86400/half)

def predict(net,ds,cfg):
    net.eval(); result=[]; dev=cfg.device; den=torch.tensor(DEN,dtype=torch.float32,device=dev)[None,:,None,None]
    with torch.no_grad():
        for batch in DataLoader(ds,batch_size=cfg.batch,shuffle=False):
            l,r,b,h=[x.to(dev) for x in batch[:4]]
            result.append((b+net(l,r,h)*den).cpu().numpy().transpose(0,2,3,1))
    return clip(np.concatenate(result))

def train_net(data,ds,ev,prep,variant,fold,cfg):
    name,s,hw,half=variant; seed(s); dev=cfg.device; amp=dev.type=='cuda'; den=torch.tensor(DEN,dtype=torch.float32,device=dev)[None,:,None,None]
    model=WeatherUNetV2(74,28,data.grid.clone()).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.001)
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    path=cfg.out/f'{fold}_{name}_resume.pth'; final=cfg.out/f'{fold}_{name}.pth'
    old=cfg.warm/f'{fold}_{name}.pth' if cfg.warm and name!='UNet_C' else None
    warm_id=None
    if old and old.exists() and cfg.epochs>20:
        with old.open('rb') as f: warm_id=hashlib.file_digest(f,'sha256').hexdigest()
    sig=(cfg.signature,'v7',SIN_DIA,LOSS,DROPOUT,fold,variant,cfg.epochs,cfg.batch,cfg.smoke,warm_id)  # V7
    start=0; recent=[]; warm_start=0
    stage_path=cfg.out/f'{fold}_{name}_ep20.pth'
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=False)
        if state['signature']!=sig: raise RuntimeError(f'Checkpoint incompatible: {path}. Use otra carpeta --out.')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); scaler.load_state_dict(state['scaler']); start=state['epoch']; recent=state['recent']; warm_start=state['warm_start']
        print(f'{fold} {name}: reanudando desde época {start}',flush=True)
    elif warm_id:
        state=torch.load(old,map_location='cpu',weights_only=False)
        # Solo checkpoints del mismo corte, procedentes del pipeline anterior.
        compatible=(state['variante']['nombre']==name and state['config']['epochs']==20 and all(np.allclose(np.asarray(state['preprocesamiento'][k]),v,rtol=1e-5,atol=1e-5) for k,v in prep.items()))
        if compatible:
            model.load_state_dict(state['model_state_dict']); start=warm_start=20
            atomic_save(state['model_state_dict'],stage_path)
            print(f'{fold} {name}: transferencia desde promedio de 20 épocas',flush=True)
        else:
            print(f'{fold} {name}: preprocesamiento distinto; se entrena desde cero.',flush=True)
    dates=data.t[ds.indices]; weights=recency(dates,half)*np.where(dates.hour%3==0,hw,1.)
    for epoch in range(start,cfg.epochs):
        seed(s+epoch+1); gen=torch.Generator().manual_seed(s+epoch+1)
        sampler=None if half is None else WeightedRandomSampler(torch.as_tensor(weights,dtype=torch.double),len(weights),replacement=True,generator=gen)
        loader=DataLoader(ds,batch_size=cfg.batch,shuffle=sampler is None,sampler=sampler,generator=gen,pin_memory=amp,num_workers=0)
        base_lr=8e-5 if warm_start else 4e-4
        lr=base_lr*(.08+.92*(1+np.cos(np.pi*(epoch-warm_start)/max(cfg.epochs-warm_start-1,1)))/2)
        for pg in opt.param_groups: pg['lr']=lr
        model.train(); losses=[]
        for l,r,b,h,y in loader:
            l,r,b,h,y=[x.to(dev) for x in (l,r,b,h,y)]; opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type,enabled=amp): p=b+model(l,r,h)*den
            err=(p.float()-y.float())/den
            loss=torch.sqrt(err.square().mean((0,2,3))+1e-8).mean() if LOSS=='metric' else err.square().mean()  # V7
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); scaler.step(opt); scaler.update(); losses.append(loss.item())
            if cfg.smoke: break
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; recent=(recent+[state])[-min(5,cfg.epochs):]
        if epoch+1==20 and cfg.epochs>20:
            stage={k:torch.stack([v[k] for v in recent]).mean(0) if state[k].is_floating_point() else state[k] for k in state}
            atomic_save(stage,stage_path)
        atomic_save(dict(signature=sig,model=state,optimizer=opt.state_dict(),scaler=scaler.state_dict(),epoch=epoch+1,recent=recent,warm_start=warm_start),path)
        print(f'{fold} | {name} | {epoch+1}/{cfg.epochs} | Loss {np.mean(losses):.6f}',flush=True)
    avg={k:torch.stack([v[k] for v in recent]).mean(0) if recent[-1][k].is_floating_point() else recent[-1][k] for k in recent[-1]}
    model.load_state_dict(avg); atomic_save(dict(model_state_dict=avg,preprocesamiento=prep,signature=sig),final)
    p=predict(model,ev,cfg)
    p20=p
    if cfg.epochs>20:
        model.load_state_dict(torch.load(stage_path,map_location='cpu',weights_only=True)); p20=predict(model,ev,cfg)
    del model,opt,scaler; gc.collect()
    if amp:torch.cuda.empty_cache()
    return p,p20

def eof(data,mask,ind,test=False):
    sc=StandardScaler().fit(data.reg[mask]); z=sc.transform(data.reg); pca=PCA(n_components=32,svd_solver='randomized',random_state=42).fit(z[mask]); pc=pca.transform(z)
    pe=pca.transform(sc.transform(data.regt)) if test else pc; h=data.ht if test else data.h
    p=np.zeros((len(ind),70,35,4),np.float32)
    for hour in HS:
        tr=np.flatnonzero(mask&(data.h==hour)); pos=np.flatnonzero(h[ind]==hour)
        if not len(pos):continue
        sc2=StandardScaler().fit(pc[tr]); a=sc2.transform(pc[tr]); b=sc2.transform(pe[ind[pos]]); w=recency(data.t[tr],45); w/=w.mean()
        for k in range(4):
            y=data.y[tr,:,:,k].reshape(len(tr),-1); py=PCA(n_components=min(24,len(tr)-1),svd_solver='randomized',random_state=42); coef=py.fit_transform(y)
            m=Ridge(alpha=30).fit(a,coef,sample_weight=w); p[pos,:,:,k]=py.inverse_transform(m.predict(b)).reshape(-1,70,35)
            if test: EOF_MODELS[(hour,k)]=(sc2,py,m)  # V6
    if test: EOF_MODELS['scaler_pca']=(sc,pca)  # V6
    return clip(p)
EOF_MODELS={}  # V6: modelos Ridge-EOF finales, se guardan para el producto

def fit_weights(blocks):
    # blocks = (predictions [N,H,W,4,M], true, hours). Pool errors, shrink hourly matrices toward global.
    M=len(NAMES); W=np.empty((8,4,M)); G=np.empty((4,M))
    def solve(Q,prior,lam):
        Q=Q/max(np.trace(Q)/M,1e-9)
        r=minimize(lambda w:w@Q@w+lam*np.sum((w-prior)**2),prior,method='SLSQP',bounds=[(0,1)]*M,constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],options={'ftol':1e-10})
        return r.x if r.success else prior
    for k in range(4):
        qs=np.zeros((8,M,M)); ns=np.zeros(8)
        for p,y,h in blocks:
            for i,hour in enumerate(HS):
                m=h==hour; e=(p[m,:,:,k,:].astype(np.float64)-y[m,:,:,k,None]).reshape(-1,M); qs[i]+=e.T@e; ns[i]+=len(e)
        qg=qs.sum(0)/ns.sum(); G[k]=solve(qg,np.ones(M)/M,.01)
        for i in range(8):
            q=qs[i]/max(ns[i],1); W[i,k]=solve(.65*q+.35*qg,G[k],.10) if ns[i] else G[k]
    return W,G

def combine(p,h,w):
    out=np.empty(p.shape[:-1],np.float32)
    for i,hour in enumerate(HS):
        m=h==hour; out[m]=np.einsum('txykm,km->txyk',p[m],w[i])
    return clip(out)

def old_test(path,data):
    # Exact prior predictions, not the V3 file. Accept original Parquet/CSV or indexed NPZ.
    if path.suffix.lower()=='.npz':
        with np.load(path) as f:
            key='pred_test' if 'pred_test' in f else 'pred_anterior'; p=f[key]; ix=f['indices_test']; assert np.array_equal(ix,data.it)
    else:
        f=pd.read_parquet(path) if path.suffix.lower()=='.parquet' else pd.read_csv(path,dtype={'id':str})
        assert f.id.is_unique and len(f)==len(data.sub) and set(f.id)==set(data.sub.id)
        f=f.set_index('id').loc[data.sub.id]; ids=data.sub.id.str.split('_',expand=True); ti=data.tt[data.it].get_indexer(pd.to_datetime(ids[0],format='%Y%m%d%H',utc=True)); rr=ids[1].astype(int).to_numpy(); cc=ids[2].astype(int).to_numpy()
        assert (ti>=0).all() and ((rr>=0)&(rr<70)&(cc>=0)&(cc<35)).all() and len(np.unique(ti*2450+rr*35+cc))==646800
        p=np.empty((264,70,35,4),np.float32); p[ti,rr,cc]=f[VARS].to_numpy()
    assert p.shape==(264,70,35,4); return clip(p)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--zip',type=Path,default=Path('hackathon-ia-pucp-2026.zip')); ap.add_argument('--out',type=Path,default=Path('optimizacion_v5')); ap.add_argument('--epochs',type=int,default=40); ap.add_argument('--batch',type=int,default=8); ap.add_argument('--warm',type=Path,help='Carpeta checkpoints_optimizacion anterior, opcional y de confianza'); ap.add_argument('--baseline',type=Path,help='Predicciones exactas del ensemble de 0.49 (NPZ/CSV/Parquet)'); ap.add_argument('--historico',type=Path,help='NPZ opcional con pred_valid e indices_valid del ensemble histórico'); ap.add_argument('--validacion-solamente',action='store_true'); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--sin-dia',action='store_true'); ap.add_argument('--extra-unets',action='store_true'); ap.add_argument('--v7',choices=['a','b','c','d','e','f','g','h','i','j']); ap.add_argument('--dropout',type=float,default=0.05); ap.add_argument('--loss',choices=['metric','mse'],default='metric'); cfg=ap.parse_args()
    global SIN_DIA,VARIANTS,NAMES,LOSS,DROPOUT  # V6/V7
    SIN_DIA=cfg.sin_dia
    if cfg.extra_unets: VARIANTS=VARIANTS+EXTRA_VARIANTS
    LOSS=cfg.loss  # V7
    DROPOUT=cfg.dropout  # V7e
    if cfg.v7: VARIANTS=V7_SETS[cfg.v7]  # V7: semillas/muestreos nuevos para diversidad
    NAMES=[v[0] for v in VARIANTS]+['Ridge_EOF']
    print('V7 | loss:',LOSS,'| sin_dia:',SIN_DIA,'| modelos:',NAMES,flush=True)
    if cfg.smoke: cfg.epochs=1; cfg.out=cfg.out/'smoke'; cfg.warm=None
    assert cfg.epochs>0 and cfg.batch>0
    cfg.out.mkdir(parents=True,exist_ok=True); cfg.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Dispositivo:',cfg.device,flush=True)
    if cfg.device.type=='cpu':torch.set_num_threads(4)
    with cfg.zip.open('rb') as f: cfg.signature=hashlib.file_digest(f,'sha256').hexdigest()
    data=Data(cfg.zip); rows=[]; blocks=[]; candidates=[]
    def run(fold,mask,ind,test=False):
        a,b,prep=data.datasets(mask,ind,test,cfg.smoke); preds=[]; early=[]
        for v in VARIANTS:
            final,ep20=train_net(data,a,b,prep,v,fold,cfg); preds.append(final); early.append(ep20)
        pe=eof(data,mask,ind,test); preds.append(pe); early.append(pe)
        return np.stack(preds,-1),np.stack(early,-1)
    for fold,cut,lo,hi in FOLDS:
        mask=data.t<utc(cut); ind=np.flatnonzero((data.t>=utc(lo))&(data.t<utc(hi))&(data.h%3==0))
        if cfg.smoke:ind=ind[:8]
        p,e=run(fold,mask,ind); y=data.y[ind]; h=data.h[ind]; candidates.append((p,e,y,h))
        np.savez_compressed(cfg.out/f'{fold}_pred.npz',indices=ind,**{n:p[...,j] for j,n in enumerate(NAMES)},**{n+'_ep20':e[...,j] for j,n in enumerate(NAMES[:len(VARIANTS)])})
    # Selección de duración únicamente con Mayo y Junio inicial, nunca con Junio final.
    early_choice=[]; stage_rows=[]
    for j,n in enumerate(NAMES):
        if n=='Ridge_EOF' or cfg.epochs<=20: early_choice.append(False); continue  # V6: antes j==3 fijo
        y=np.concatenate([b[2] for b in candidates[:2]])
        f=np.concatenate([b[0][...,j] for b in candidates[:2]]); e=np.concatenate([b[1][...,j] for b in candidates[:2]])
        mf=metrics(n+' final',f,y); me=metrics(n+' ep20',e,y); early_choice.append(me['Score']>mf['Score']); stage_rows.extend([mf,me])
    if stage_rows:
        print('Selección de épocas (solo calibración):',flush=True); print(pd.DataFrame(stage_rows).to_string(index=False),flush=True); pd.DataFrame(stage_rows).to_csv(cfg.out/'seleccion_epocas.csv',index=False)
    print('Usar checkpoint de 20 épocas:',dict(zip(NAMES,early_choice)),flush=True)
    for (fold,*_), (p,e,y,h) in zip(FOLDS,candidates):
        for j,n in enumerate(NAMES):
            if early_choice[j]: p[...,j]=e[...,j]
            rows.append(dict(Corte=fold,**metrics(n,p[...,j],y)))
        blocks.append((p,y,h))
    # Elegir granularidad temporal con una evaluación de avance Mayo -> Junio inicial.
    w_m,g_m=fit_weights(blocks[:1]); p,y,h=blocks[1]
    use_hour=metrics('hora',combine(p,h,w_m),y)['Score']>=metrics('global',combine(p,h,np.repeat(g_m[None],8,0)),y)['Score']
    print('Pesos seleccionados con avance Mayo -> Junio inicial:', 'hora UTC' if use_hour else 'globales',flush=True)
    w,g=fit_weights(blocks[:2]); np.save(cfg.out/'pesos_hora.npy',w); np.save(cfg.out/'pesos_globales.npy',g)
    pd.DataFrame([dict(Hora=h,Variable=k,**dict(zip(NAMES,w[i,j]))) for i,h in enumerate(HS) for j,k in enumerate(VARS)]).to_csv(cfg.out/'pesos_hora.csv',index=False)
    for (fold,*_), (p,y,h) in zip(FOLDS,blocks):
        rows.append(dict(Corte=fold,**metrics('Ensemble global',combine(p,h,np.repeat(g[None],8,0)),y)))
        rows.append(dict(Corte=fold,**metrics('Ensemble por hora',combine(p,h,w),y)))
    selected_w=w if use_hour else np.repeat(g[None],8,0)
    table=pd.DataFrame(rows); print(table.to_string(index=False),flush=True); table.to_csv(cfg.out/'metricas_temporales.csv',index=False)
    p,y,h=blocks[-1]; met=metrics('Ensemble seleccionado',combine(p,h,selected_w),y)
    print('Comprobación Junio final:',met,flush=True)
    if not cfg.smoke: print('Referencia histórica 0.521656; pipeline anterior 0.524236. Diferencia contra anterior:',met['Score']-.524236,flush=True)
    if cfg.historico and not cfg.smoke:
        with np.load(cfg.historico) as f:
            ix=f['indices_valid']; target=np.flatnonzero((data.t>=utc('2024-06-24'))&(data.t<utc('2024-07-01'))&(data.h%3==0)); pos=pd.Index(ix).get_indexer(target); assert (pos>=0).all(); old=f['pred_valid'][pos]
        p,y,h=blocks[-1]; print('Comparación histórica:',metrics('Historico',old,y),flush=True); print('Mezcla histórica 50/50 (diagnóstico; no calibrada):',metrics('Mezcla',clip(.5*old+.5*combine(p,h,selected_w)),y),flush=True)
    if cfg.validacion_solamente or cfg.smoke:return
    p,e=run('FINAL',np.ones(len(data.x),bool),data.it,True)
    for j,use_early in enumerate(early_choice):
        if use_early:p[...,j]=e[...,j]
    new=combine(p,data.ht[data.it],selected_w); globalp=combine(p,data.ht[data.it],np.repeat(g[None],8,0)); hourly=combine(p,data.ht[data.it],w)
    payload=dict(pred_nueva=new,pred_global=globalp,pred_horaria=hourly,indices_test=data.it,pesos=selected_w,usar_ep20=early_choice,**{n:p[...,j] for j,n in enumerate(NAMES)})
    if cfg.baseline:
        old=old_test(cfg.baseline,data); payload.update(pred_anterior=old,pred_mezcla=clip(.5*old+.5*new)); print('Mezcla 50/50 guardada; score Kaggle desconocido.',flush=True)
    else: print('No se encontró el ensemble anterior: solo se guardará el nuevo. Use --baseline para combinar.',flush=True)
    np.savez_compressed(cfg.out/'predicciones_finales.npz',**payload)
    import joblib; joblib.dump(dict(eof=EOF_MODELS,pesos=selected_w,usar_ep20=early_choice,nombres=NAMES,sin_dia=SIN_DIA),cfg.out/'artefactos_producto.joblib')  # V6
    print('Finalizado: NPZ y checkpoints. No se generó Parquet ni submission.',flush=True)
if __name__=='__main__':main()
