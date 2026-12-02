#!/usr/bin/env python
"""Supplement existing partial prelabels with v18 reviewed-data predictions."""
from __future__ import annotations
import argparse,json,statistics
from datetime import datetime
from pathlib import Path
import cv2,numpy as np

APP_ROOT=Path(r'D:\陈曦\lab\yolo-toolkit')
IMAGE_EXTS=('.png','.jpg','.jpeg','.webp','.bmp')

def imread_u(p):
    return cv2.imdecode(np.fromfile(str(p),dtype=np.uint8),cv2.IMREAD_COLOR)

def iou(a,b):
    ix0=max(float(a['x0']),float(b['x0']));iy0=max(float(a['y0']),float(b['y0']))
    ix1=min(float(a['x1']),float(b['x1']));iy1=min(float(a['y1']),float(b['y1']))
    inter=max(0,ix1-ix0)*max(0,iy1-iy0)
    aa=(float(a['x1'])-float(a['x0']))*(float(a['y1'])-float(a['y0']))
    bb=(float(b['x1'])-float(b['x0']))*(float(b['y1'])-float(b['y0']))
    return inter/max(1e-6,aa+bb-inter)

def nms(boxes,thr=.45):
    out=[]
    for b in sorted(boxes,key=lambda x:float(x.get('conf',0)),reverse=True):
        if all(iou(b,k)<thr for k in out):out.append(b)
    return out

def infer(model,img,conf,device=0):
    r=model.predict(img,imgsz=960,conf=conf,device=device,verbose=False)[0]
    out=[]
    for b in r.boxes:
        x0,y0,x1,y1=map(float,b.xyxy[0].tolist());cid=int(b.cls.item())
        out.append({'cls':model.names[cid],'conf':float(b.conf.item()),'x0':x0,'y0':y0,'x1':x1,'y1':y1})
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--images',required=True);ap.add_argument('--labels',required=True);ap.add_argument('--prelabel',default='');ap.add_argument('--classes',required=True);ap.add_argument('--conf',type=float,default=.15);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--device',default='0')
    args=ap.parse_args();from ultralytics import YOLO
    model=YOLO(args.model);classes=json.loads(Path(args.classes).read_text(encoding='utf-8'))['classes'];name_to_id={x['name']:i for i,x in enumerate(classes)};targets=set(model.names.values())
    imgs=sorted(p for p in Path(args.images).rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if args.limit:imgs=imgs[:args.limit]
    now=datetime.now().strftime('%Y-%m-%d %H:%M:%S');updated=0;added=0;by_class={}
    for n,img_path in enumerate(imgs,1):
        jp=Path(args.labels)/(img_path.stem+'.json')
        if not jp.exists():continue
        meta=json.loads(jp.read_text(encoding='utf-8'))
        if meta.get('reviewed'):continue
        img=imread_u(img_path)
        if img is None:continue
        h,w=img.shape[:2];pred=[]
        pred+=infer(model,img,args.conf,args.device)
        if w>600 and h>400:
            for box in ((55,55,min(250,w),h),(0,0,min(445,w),h)):
                x0,y0,x1,y1=map(int,box);crop=img[y0:y1,x0:x1]
                if crop.size==0:continue
                for b in infer(model,crop,args.conf,args.device):
                    b['x0']+=x0;b['x1']+=x0;b['y0']+=y0;b['y1']+=y0;pred.append(b)
        mapped=[]
        for b in pred:
            if b['cls'] not in targets or b['cls'] not in name_to_id:continue
            b['id']=name_to_id[b['cls']];b['origin']='prelabel';b['method']='v18_reviewed286'
            b['x0']=max(0.0,min(w-1,b['x0']));b['x1']=max(b['x0']+1,min(w,b['x1']));b['y0']=max(0.0,min(h-1,b['y0']));b['y1']=max(b['y0']+1,min(h,b['y1']));mapped.append(b)
        boxes=meta.get('boxes',[]);before=len(boxes)
        for cls in targets:
            old=[b for b in boxes if b.get('cls')==cls];new=[b for b in mapped if b['cls']==cls]
            if not new:continue
            merged=nms(old+new,.45);boxes=[b for b in boxes if b.get('cls')!=cls]+merged
        # session rows stay a fixed list width/height per image.
        rows=[b for b in boxes if b.get('cls')=='session_item']
        if len(rows)>=2:
            sx0=statistics.median(float(b['x0']) for b in rows);sx1=statistics.median(float(b['x1']) for b in rows);sh=statistics.median(float(b['y1'])-float(b['y0']) for b in rows)
            for b in rows:
                cy=(float(b['y0'])+float(b['y1']))/2;b.update(x0=sx0,x1=sx1,y0=cy-sh/2,y1=cy+sh/2)
        wc=next((b for b in boxes if b.get('cls')=='wechat_button'),None)
        if wc:
            ww=float(wc['x1'])-float(wc['x0']);wh=float(wc['y1'])-float(wc['y0']);wcx=(float(wc['x0'])+float(wc['x1']))/2;wcy=(float(wc['y0'])+float(wc['y1']))/2;dcx=wcx+.5;dcy=wcy+143.95
            boxes=[b for b in boxes if b.get('cls')!='discover_button'];boxes.append({'cls':'discover_button','id':name_to_id['discover_button'],'x0':round(dcx-ww/2,1),'y0':round(dcy-wh/2,1),'x1':round(dcx+ww/2,1),'y1':round(dcy+wh/2,1),'origin':'prelabel','conf':.95,'method':'v11_relative_to_wechat'})
        boxes.sort(key=lambda b:(b.get('id',0),b.get('y0',0),b.get('x0',0)))
        added+=max(0,len(boxes)-before)
        for b in boxes:by_class[b['cls']]=by_class.get(b['cls'],0)+1
        meta['boxes']=boxes;meta['updated_at']=now;meta['model']='v11+v16+v17+v18_reviewed286'
        jp.write_text(json.dumps(meta,ensure_ascii=False,indent=1),encoding='utf-8')
        lines=[]
        for b in boxes:
            x0,y0,x1,y1=map(float,(b['x0'],b['y0'],b['x1'],b['y1']));lines.append(f"{b['id']} {(x0+x1)/2/w:.6f} {(y0+y1)/2/h:.6f} {(x1-x0)/w:.6f} {(y1-y0)/h:.6f}")
        (Path(args.labels)/(img_path.stem+'.txt')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
        if args.prelabel:
            pp=Path(args.prelabel)/(img_path.stem+'.json');(Path(args.prelabel)/(img_path.stem+'.txt')).write_text('\n'.join(lines)+'\n',encoding='utf-8');pp.write_text(json.dumps(meta,ensure_ascii=False,indent=1),encoding='utf-8')
        updated+=1
        if n%25==0 or n==len(imgs):print('progress',n,'/',len(imgs),'updated',updated,'net_added',added)
    print(json.dumps({'updated':updated,'net_added':added,'by_class':by_class},ensure_ascii=False,indent=2))
if __name__=='__main__':raise SystemExit(main())
