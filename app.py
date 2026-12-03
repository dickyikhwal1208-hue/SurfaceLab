import os, io, time
from pathlib import Path
from datetime import datetime
from xml.sax.saxutils import escape
import streamlit as st
import numpy as np
import pandas as pd
import cv2, pywt, joblib
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

st.set_page_config(page_title='SurfaceLab | Matematika 3', page_icon='🔬', layout='wide', initial_sidebar_state='expanded')
st.markdown("""<style>
.block-container {max-width: 1400px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {background: #10243b;}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p, [data-testid="stSidebar"] h2 {color: #e6effa !important;}
[data-testid="stMetric"] {border: 1px solid #8193a455; border-radius: 12px; padding: 16px;}
.hero {background: linear-gradient(120deg,#10243b,#185d8d); color:white; padding:28px; border-radius:16px; margin-bottom:20px;}
.hero h1 {color:white; font-size:2rem; margin:0; padding:0;}
.hero p {color:#dbeafe; margin:8px 0 0;}
</style>""", unsafe_allow_html=True)
BASE=Path(__file__).resolve().parent
ROOT=Path(os.getenv('MVTEC_PATH',str(BASE/'sample_images')))
OUT=Path(os.getenv('PROJECT_PATH',str(BASE/'results')))
MODEL_PATH=BASE/'models'/'trained_models.joblib'
@st.cache_resource
def load_bundle(path, stamp):
    return joblib.load(path)
path=MODEL_PATH
if not path.exists():
    st.error('Model tidak ditemukan di folder models/.'); st.stop()
b=load_bundle(str(path),path.stat().st_mtime)
cfg=b['config']; size=cfg['image_size']; wave=cfg['wavelet']; level=cfg['dwt_level']
models=b['models']; methods=list(models); metrics=b['metrics']; categories=cfg['categories']

def entropy(e):
    e=np.asarray(e,dtype=np.float64).ravel(); total=e.sum()
    if total<=0:return 0.0
    p=e/total; p=p[p>0]; return float(-np.sum(p*np.log2(p)))

def process(im):
    original=np.array(im.convert('RGB'))
    gray=cv2.cvtColor(original,cv2.COLOR_RGB2GRAY)
    norm=cv2.resize(gray,(size,size),interpolation=cv2.INTER_AREA).astype(np.float32)/255.0
    a=cv2.GaussianBlur(norm,(3,3),sigmaX=0.5) if cfg['use_filter'] else norm.copy()
    return original,norm,a

def extract(a):
    m=np.abs(np.fft.fftshift(np.fft.fft2(a,norm='ortho'))); e=m**2
    fy=np.fft.fftshift(np.fft.fftfreq(a.shape[0])); fx=np.fft.fftshift(np.fft.fftfreq(a.shape[1])); X,Y=np.meshgrid(fx,fy); r=np.sqrt(X**2+Y**2)
    total=e.sum()+1e-12; c=np.sum(r*e)/total
    f=dict(zip(['FFT_Mean','FFT_Std','FFT_Energy','FFT_Entropy','FFT_Low_Ratio','FFT_Mid_Ratio','FFT_High_Ratio','FFT_Centroid','FFT_Variance','FFT_Peak'],[m.mean(),m.std(),e.sum(),entropy(e),e[r<.10].sum()/total,e[(r>=.10)&(r<.25)].sum()/total,e[r>=.25].sum()/total,c,np.sum((r-c)**2*e)/total,m.max()]))
    w=pywt.wavedec2(a,wavelet=wave,level=level); bands={f'LL{level}':w[0]}
    for i,(h,v,d) in enumerate(w[1:]):
        for key,val in zip('HVD',(h,v,d)):bands[f'{key}{level-i}']=val
    for name,band in bands.items():
        for key,val in zip(['Mean','Std','Energy','Entropy','MeanAbs'],[band.mean(),band.std(),(band**2).sum(),entropy(band**2),np.abs(band).mean()]):f[f'DWT_{name}_{key}']=val
    arr,_=pywt.coeffs_to_array(w)
    _,(h,v,d)=pywt.dwt2(a,wave); heat=cv2.resize(np.sqrt(h**2+v**2+d**2),(size,size)); heat=(heat-heat.min())/(heat.max()-heat.min()+1e-12)
    return pd.DataFrame([f]),np.log1p(m),np.log1p(np.abs(arr)),heat

def predict(im,name,category):
    original,norm,a=process(im); f,spectrum,arr,heat=extract(a); rows=[]
    for method,model in models.items():
        x=f[b['feature_sets'][method]]; t=time.perf_counter(); pred=int(model.predict(x)[0]); p=float(model.predict_proba(x)[0,list(model.classes_).index(1)])
        rows.append({'Time':datetime.now().isoformat(timespec='seconds'),'File':name,'Category':category,'Model':method,'Prediction':'Defective' if pred else 'Normal','Defective probability':p,'Prediction ms':(time.perf_counter()-t)*1000})
    return rows,[original,norm,a,spectrum,arr,heat]

def images(cat):
    return sorted(p for split in ['train','test'] for p in (ROOT/cat/split).rglob('*') if p.is_file() and p.suffix.lower() in ['.png','.jpg','.jpeg'])

def visuals(data,threshold):
    mask=(data[-1]>threshold).astype(np.uint8)*255
    fig,axs=plt.subplots(2,4,figsize=(15,8)); overlay=data[2]
    for ax,img,title,cmap in zip(axs.flat,data+[mask,overlay],['Original','Normalized','Filtered','FFT','DWT','Energy heatmap','Estimated mask','Overlay'],[None,'gray','gray','inferno','gray','jet','gray','gray']):
        ax.imshow(img,cmap=cmap); ax.set_title(title); ax.axis('off')
    axs.flat[-1].imshow(np.ma.masked_where(mask==0,mask),cmap='autumn',alpha=.5,vmin=0,vmax=255)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption('Heatmap energi Wavelet dan mask heuristik, bukan lokalisasi Random Forest yang tervalidasi.')

st.session_state.setdefault('history',[])
st.sidebar.markdown('## SurfaceLab')
st.sidebar.caption('MATEMATIKA 3 • MVTec AD')
st.markdown('<div class="hero"><h1>Industrial Surface Defect Detection</h1><p>Comparative Analysis of 2D FFT and 2D DWT · Random Forest</p></div>',unsafe_allow_html=True)
menu=st.sidebar.radio('Menu',['Home','Dataset Explorer','Image Detection','Image Processing','Model Evaluation','Model Comparison','Category Evaluation','Segmentation Evaluation','History & Report'])
st.sidebar.divider()
st.sidebar.caption('5 kategori tekstur · 3 model klasifikasi')
st.sidebar.markdown('**Developed by**')
st.sidebar.markdown('**DICKY IKHWAL**')
st.sidebar.caption('NRP: 2126640019')
st.caption('Final Project Matematika 3 | DICKY IKHWAL | NRP: 2126640019 | 1 EA STr-LJ | PENS')
st.header(menu)
if menu=='Home':
    st.write('Perbandingan tiga Random Forest terlatih pada gabungan lima kategori tekstur.')
    a,c,d,e=st.columns(4); a.metric('Kategori',len(categories)); c.metric('Model',len(models)); d.metric('Testing images',len(b['y_test']))
    best=metrics['F1-score'].max(); e.metric('F1-score tertinggi',f'{best:.1%}')
    st.caption('Model dengan F1-score tertinggi pada testing data: '+', '.join(metrics.loc[np.isclose(metrics['F1-score'],best),'Model'].astype(str)))
    st.subheader('Perbandingan performa aktual')
    st.bar_chart(metrics.set_index('Model')[['Accuracy','Precision','Recall','F1-score','ROC-AUC']])
    st.subheader('Alur analisis')
    st.markdown('**Citra → Preprocessing → FFT / DWT → Random Forest → Prediksi → Evaluasi**')
    st.dataframe(metrics,use_container_width=True); st.info('Supervised split 70:30, bukan benchmark anomaly detection asli MVTec AD.')
elif menu=='Dataset Explorer':
    cat=st.selectbox('Kategori',categories); paths=images(cat)
    st.caption('Menampilkan citra yang tersedia di repository, bukan seluruh dataset asli.')
    if not paths: st.info('Belum ada citra contoh. Tambahkan citra ke sample_images atau gunakan Upload pada Image Detection.')
    st.write('Jumlah citra tersedia:',len(paths)); kind=st.radio('Kelas',['Normal','Defective']); paths=[p for p in paths if (p.parent.name=='good')==(kind=='Normal')]
    if paths:
        p=st.selectbox('Citra',paths,format_func=lambda p:str(p.relative_to(ROOT)))
        st.image(str(p),width=450)
        if kind=='Defective':
            mask=ROOT/cat/'ground_truth'/p.parent.name/(p.stem+'_mask.png')
            if mask.exists():st.image(str(mask),caption='Ground truth',width=350)
elif menu in ['Image Detection','Image Processing']:
    cat=st.selectbox('Kategori (informasi saja)',categories); source=st.radio('Sumber',['Upload','Dataset']); threshold=st.slider('Threshold mask',0.0,1.0,.65,.05)
    items=[]
    if source=='Upload':
        items=[(f.name,f.getvalue()) for f in st.file_uploader('JPG/PNG',type=['jpg','jpeg','png'],accept_multiple_files=True)]
    else:
        paths=images(cat)
        if not paths: st.info('Belum ada citra contoh; pilih Upload untuk menggunakan gambar sendiri.')
        selected=st.multiselect('Pilih citra',paths,format_func=lambda p:str(p.relative_to(ROOT))); items=[(str(p.relative_to(ROOT)),p.read_bytes()) for p in selected]
    if st.button('Proses dan prediksi',disabled=not items):
        results=[]
        for name,raw in items:
            try:
                with Image.open(io.BytesIO(raw)) as im: rows,data=predict(im,name,cat)
                results.append((name,rows,data)); st.session_state.history.extend(rows)
            except Exception as exc:st.error(f'{name}: {exc}')
        st.session_state['last_results']=results
    for name,rows,data in st.session_state.get('last_results',[]):
        st.subheader(name)
        for col,row in zip(st.columns(len(rows)),rows):
            with col:
                st.metric(row['Model'],row['Prediction'])
                st.progress(row['Defective probability'],text=f"Probabilitas cacat: {row['Defective probability']:.1%}")
                if row['Prediction']=='Defective': st.error('Defective')
                else: st.success('Normal')
        st.dataframe(pd.DataFrame(rows),use_container_width=True); visuals(data,threshold)
    st.caption('Kategori dipilih manual; model gabungan tidak mengenali kategori otomatis.')
elif menu=='Model Evaluation':
    st.dataframe(metrics,use_container_width=True); method=st.selectbox('Model',methods); y=b['y_test']; pred=b['predictions'][method]; cm=confusion_matrix(y,pred['y_pred'],labels=[0,1]); fig,ax=plt.subplots(); ax.imshow(cm,cmap='Blues'); ax.set_xticks([0,1],['Normal','Defective']); ax.set_yticks([0,1],['Normal','Defective']); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    for i in range(2):
        for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    st.pyplot(fig); plt.close(fig)
    fig,ax=plt.subplots()
    for m in methods:
        fpr,tpr,_=roc_curve(y,b['predictions'][m]['y_prob']); ax.plot(fpr,tpr,label=m)
    ax.plot([0,1],[0,1],'k--'); ax.set(xlabel='False positive rate',ylabel='True positive rate'); ax.legend(); st.pyplot(fig); plt.close(fig)
elif menu=='Model Comparison':
    st.bar_chart(metrics.set_index('Model')[['Accuracy','Precision','Recall','F1-score','ROC-AUC']]); st.dataframe(metrics)
    if (OUT/'computational_time.csv').exists():
        times=pd.read_csv(OUT/'computational_time.csv'); st.dataframe(times); st.bar_chart(times.set_index('Model')[['Extraction_Time_ms','Inference_Time_ms']])
elif menu=='Category Evaluation':
    st.header('Evaluasi per kategori')
    st.caption('Evaluasi tiga model gabungan pada subset testing setiap kategori, bukan 15 model terpisah.')
    path=OUT/'category_metrics.csv'
    if not path.exists():
        st.warning('File category_metrics.csv tidak tersedia.'); st.stop()
    df=pd.read_csv(path)
    selected=st.multiselect('Kategori',categories,default=categories)
    metric=st.selectbox('Metrik',['Accuracy','Precision','Recall','F1-score','ROC-AUC'])
    subset=df[df['Category'].isin(selected)]
    if not subset.empty:
        st.bar_chart(subset.pivot(index='Category',columns='Model',values=metric))
        st.dataframe(subset,use_container_width=True)
    best=OUT/'best_models_by_category.csv'
    if best.exists():
        st.subheader('F1-score tertinggi pada testing data')
        st.dataframe(pd.read_csv(best),use_container_width=True)
    st.caption('Perbandingan deskriptif; bukan validasi independen setelah pemilihan model.')
    st.download_button('Unduh evaluasi kategori',path.read_bytes(),path.name,'text/csv')
elif menu=='Segmentation Evaluation':
    st.header('Validasi segmentasi Wavelet')
    st.caption('Threshold tetap 0,65; evaluasi pada citra cacat testing yang memiliki ground truth. Mask merupakan heuristik energi Wavelet, bukan keluaran lokalisasi RF.')
    path=OUT/'segmentation_metrics.csv'
    if not path.exists():
        st.warning('File segmentation_metrics.csv tidak tersedia.'); st.stop()
    df=pd.read_csv(path)
    selected=st.multiselect('Kategori',categories,default=categories)
    subset=df[df['Category'].isin(selected)]
    if not subset.empty:
        a,c,d=st.columns(3); a.metric('Citra dievaluasi',len(subset)); c.metric('Mean IoU',f"{subset['IoU'].mean():.3f}"); d.metric('Mean Dice',f"{subset['Dice'].mean():.3f}")
        st.bar_chart(subset.groupby('Category')[['IoU','Dice']].mean())
        st.dataframe(subset,use_container_width=True)
        cat=st.selectbox('Kategori contoh',sorted(subset['Category'].unique()))
        examples=subset[subset['Category']==cat].reset_index(drop=True)
        idx=st.selectbox('Citra testing',range(len(examples)),format_func=lambda i: str(examples.iloc[i]['Defect Type'])+'/'+str(examples.iloc[i]['Image']))
        row=examples.iloc[idx]
        ip=ROOT/cat/'test'/str(row['Defect Type'])/str(row['Image'])
        mp=ROOT/cat/'ground_truth'/str(row['Defect Type'])/(ip.stem+'_mask.png')
        if ip.exists() and mp.exists():
            with Image.open(ip) as im: original,norm,a=process(im)
            _,_,_,heat=extract(a)
            pred=heat>.65
            with Image.open(mp) as im: true=cv2.resize(np.array(im.convert('L')),(size,size),interpolation=cv2.INTER_NEAREST)>0
            inter=np.logical_and(pred,true).sum(); union=np.logical_or(pred,true).sum(); total=pred.sum()+true.sum()
            st.write(f'IoU: {inter/union if union else 1:.3f} | Dice: {2*inter/total if total else 1:.3f}')
            fig,axs=plt.subplots(1,5,figsize=(15,4))
            for ax,img,title,cmap in zip(axs,[original,a,heat,pred,true],['Original','Processed','Heatmap','Predicted mask','Ground truth'],[None,'gray','jet','gray','gray']):
                ax.imshow(img,cmap=cmap); ax.set_title(title); ax.axis('off')
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        else: st.warning('Citra atau mask asli belum tersedia di repository. Grafik dan metrik evaluasi asli tetap ditampilkan.')
    for filename in ['segmentation_comparison.png','segmentation_visualization.png']:
        if (OUT/filename).exists(): st.image(str(OUT/filename),caption=filename)
    st.download_button('Unduh metrik segmentasi',path.read_bytes(),path.name,'text/csv')
else:
    hist=pd.DataFrame(st.session_state.history); st.metric('Jumlah prediksi dalam sesi',len(hist)); st.dataframe(hist); st.caption('Histori tersimpan selama sesi dashboard.')
    st.download_button('Download histori CSV',hist.to_csv(index=False),'history.csv','text/csv'); st.download_button('Download metrik CSV',metrics.to_csv(index=False),'metrics.csv','text/csv')
    buf=io.BytesIO(); styles=getSampleStyleSheet(); story=[Paragraph('FFT vs DWT - Evaluation Report',styles['Title']), Paragraph('Final Project Matematika 3',styles['Normal']), Paragraph('DICKY IKHWAL | NRP: 2126640019',styles['Normal']), Spacer(1,12)]
    sections=[('Model metrics',metrics),('Testing history',hist)]
    for filename in ['category_metrics.csv','best_models_by_category.csv','segmentation_metrics.csv','segmentation_summary.csv']:
        p=OUT/filename
        if p.exists():
            st.download_button('Unduh '+filename,p.read_bytes(),filename,'text/csv',key=filename)
            if filename!='segmentation_metrics.csv': sections.append((filename,pd.read_csv(p)))
    for title,df in sections:
        story.append(Paragraph(title,styles['Heading2']))
        for row in df.to_dict('records'):
            story.append(Paragraph(escape(' | '.join(f'{k}: {v:.4f}' if isinstance(v,float) else f'{k}: {v}' for k,v in row.items())),styles['BodyText'])); story.append(Spacer(1,8))
    SimpleDocTemplate(buf).build(story); st.download_button('Download laporan PDF',buf.getvalue(),'report.pdf','application/pdf')


st.divider()
st.caption("SurfaceLab | Final Project Matematika 3 | Developed by DICKY IKHWAL | NRP: 2126640019")
