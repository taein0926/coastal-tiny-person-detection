"""고정 표본 정답과 전체 프레임 예측을 대조한다. 임계값을 영상으로 최적화하지 않는다."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_ground_truth(root,suite,verify_images=True):
    path=root/suite['ground_truth']['file']
    if digest(path)!=suite['ground_truth']['sha256']:raise ValueError('정답 파일 해시 불일치')
    gt=load(path);tasks=load(root/'data/video_evaluation/annotation_tasks.json')
    expected={(t['video_id'],t['frame_index']):t for t in tasks}
    actual={(im['video_id'],im['frame_index']):im for im in gt['images']}
    if len(actual)!=len(gt['images']) or set(expected)!=set(actual) or len(actual)!=39:
        raise ValueError('고정된 39개 표본과 정답 프레임이 다릅니다.')
    videos={v['id']:v for v in suite['videos']}
    image_ids={im['id'] for im in gt['images']}
    if len(image_ids)!=39:raise ValueError('정답 이미지 ID 중복')
    for key,im in actual.items():
        if im['status']!='reviewed_with_exclusions' or not im['exhaustive_person_review']:
            raise ValueError('최종 검수하지 않은 표본이 있습니다.')
        v=videos[im['video_id']]
        if not 0<=im['frame_index']<v['frames'] or im['video_sha256']!=v['sha256']:
            raise ValueError('정답과 영상 명세 불일치')
        if (im['width'],im['height'])!=(v['width'],v['height']):raise ValueError('원본 좌표 크기 불일치')
        if im['image_sha256']!=expected[key]['image_sha256']:raise ValueError('표본 이미지 해시 기록 불일치')
        if verify_images:
            frame_path=root/'data/video_evaluation'/im['file_name']
            if digest(frame_path)!=im['image_sha256']:raise ValueError('표본 이미지 파일 변경')
    imap={im['id']:im for im in gt['images']}
    for field in ['annotations','exclusions']:
        if len({a['id'] for a in gt[field]})!=len(gt[field]):raise ValueError('정답/제외 영역 ID 중복')
        for a in gt[field]:
            im=imap.get(a['image_id'])
            if im is None:raise ValueError('정답 이미지 누락')
            x,y,w,h=a['bbox']
            if not all(math.isfinite(n) for n in [x,y,w,h]) or not (0<=x<x+w<=im['width'] and 0<=y<y+h<=im['height']):
                raise ValueError('정답 좌표 오류')
    return gt


def overlap(a,b,prediction_area=False):
    x,y,w,h=a;u,v,s,t=b
    inter=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
    divisor=w*h if prediction_area else w*h+s*t-inter
    return inter/divisor if divisor>0 else 0


def score(gt,predictions,threshold,iou):
    if not math.isfinite(threshold) or not 0<=threshold<=1.000001:raise ValueError('고정 임계값 오류')
    normal=defaultdict(list);ignored=defaultdict(list)
    for a in gt['annotations']:normal[a['image_id']].append(a)
    for a in gt['exclusions']:ignored[a['image_id']].append(a)
    used=set();fp=0;ignored_count=0
    selected=sorted((p for p in predictions if p['score']>=threshold),key=lambda p:-p['score'])
    for p in selected:
        options=[(overlap(p['bbox'],a['bbox']),a) for a in normal[p['image_id']] if a['id'] not in used]
        quality,best=max(options,key=lambda pair:pair[0]) if options else (0,None)
        if best is not None and quality>=iou:used.add(best['id'])
        elif any(overlap(p['bbox'],a['bbox'],True)>=.5 for a in ignored[p['image_id']]):ignored_count+=1
        else:fp+=1
    def subset(predicate):
        items=[a for a in gt['annotations'] if predicate(a)];hits=sum(a['id'] in used for a in items)
        return dict(positives=len(items),hits=hits,misses=len(items)-hits,recall=hits/len(items) if items else None)
    n=len(gt['images']);tp=len(used)
    return dict(images=n,score_threshold=threshold,iou=iou,person=subset(lambda a:True),
        water_person=subset(lambda a:a['water'] is True),
        small_water_person=subset(lambda a:a['water'] is True and 2<=math.sqrt(a['bbox'][2]*a['bbox'][3])<20),
        water_size_groups={label:subset(lambda a,lo=lo,hi=hi:a['water'] is True and lo<=math.sqrt(a['bbox'][2]*a['bbox'][3])<hi)
            for label,lo,hi in [('2<=s<8',2,8),('8<=s<12',8,12),('12<=s<20',12,20),('20<=s',20,float('inf'))]},
        wave_occluded_water_person=subset(lambda a:a['water'] is True and a.get('wave_occluded') is True),
        false_positives=fp,false_positives_per_image=fp/n if n else None,
        precision=tp/(tp+fp) if tp+fp else None,ignored_predictions=ignored_count,
        matched_annotation_ids=sorted(used))


def read_predictions(path,video,gt,threshold):
    # 전체 프레임 누락을 거부하고, 미주석 프레임을 음성으로 채점하지 않는다.
    sample={im['frame_index']:im['id'] for im in gt['images'] if im['video_id']==video['id']}
    result=[];count=0
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            record=json.loads(line)
            if type(record.get('frame')) is not int or record['frame']!=count:raise ValueError('예측 프레임 누락·중복·순서 불일치')
            for b in record['boxes']:
                if len(b)!=5 or not all(isinstance(v,(float,int)) and math.isfinite(v) for v in b):raise ValueError('예측 박스 형식 오류')
                x,y,r,t,confidence=b
                if not (0<=x<r<=video['width'] and 0<=y<t<=video['height'] and 0<=confidence<=1):raise ValueError('예측 좌표·점수 오류')
                if count in sample and confidence>=threshold:
                    result.append(dict(image_id=sample[count],bbox=[x,y,r-x,t-y],score=confidence))
            count+=1
    if count!=video['frames']:raise ValueError('예측 전체 프레임 수 불일치')
    return result


def score_suite(root,out,suite,gt=None):
    gt=gt or validate_ground_truth(root,suite)
    locked=load(out/'locked_protocol.json')
    if locked['suite_sha256']!=digest(root/'data/video_evaluation/suite.json') or locked['ground_truth_sha256']!=suite['ground_truth']['sha256']:
        raise ValueError('평가 프로토콜 또는 정답이 변경됐습니다.')
    report=dict(scope=gt['info']['scope'],review_level=gt['info']['review_level'],
        ground_truth_sha256=suite['ground_truth']['sha256'],thresholds=locked['thresholds'],
        matching='점수 내림차순 1:1 IoU 매칭. 정답 우선, 이후 불확실 영역과 예측 면적의 50% 이상 겹치면 오탐 제외.',
        video_predictions_sha256={},models={})
    for model in ['public','finetuned']:
        predictions=[];per_video={};report['video_predictions_sha256'][model]={}
        threshold=locked['thresholds'][model]
        for video in suite['videos']:
            folder=out/video['id'];protocol=load(folder/'protocol.json');summary=load(folder/'summary.json')
            if protocol['input_sha256']!=video['sha256'] or protocol['frames']!=video['frames'] or protocol['score_by_model'][model]!=threshold:
                raise ValueError('개별 영상 프로토콜 불일치')
            if not summary.get('verified') or summary['models'][model]['checkpoint_sha256']!=locked['checkpoint_sha256'][model]:
                raise ValueError('개별 영상 모델 해시 불일치')
            path=folder/(model+'_predictions.jsonl')
            pred=read_predictions(path,video,gt,threshold);predictions+=pred
            report['video_predictions_sha256'][model][video['id']]=digest(path)
            subset=dict(images=[im for im in gt['images'] if im['video_id']==video['id']],
                annotations=[a for a in gt['annotations'] if any(im['id']==a['image_id'] and im['video_id']==video['id'] for im in gt['images'])],
                exclusions=[a for a in gt['exclusions'] if any(im['id']==a['image_id'] and im['video_id']==video['id'] for im in gt['images'])])
            per_video[video['id']]={str(iou):score(subset,pred,threshold,iou) for iou in [.3,.5]}
        combined={str(iou):score(gt,predictions,threshold,iou) for iou in [.3,.5]}
        macro={str(iou):{metric:sum(values)/len(values) if values else None
            for metric in ['person','water_person','small_water_person','wave_occluded_water_person']
            for values in [[v[str(iou)][metric]['recall'] for v in per_video.values() if v[str(iou)][metric]['recall'] is not None]]}
            for iou in [.3,.5]}
        report['models'][model]=dict(micro=combined,per_video=per_video,video_macro_recall=macro)
    (out/'recall_metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['# 고정 표본 재현율 평가','',gt['info']['scope'],'',gt['info']['review_level'],'',
        '| 모델 | IoU | 사람 TP/정답 | 사람 재현율 | 작은 수영자 TP/정답 | 작은 수영자 재현율 | 오탐/표본 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    def percent(value):return '해당 정답 없음' if value is None else f'{value:.2%}'
    for model in ['public','finetuned']:
        for iou,r in report['models'][model]['micro'].items():
            p,s=r['person'],r['small_water_person']
            lines.append(f'| {model} | {iou} | {p["hits"]}/{p["positives"]} | {percent(p["recall"])} | {s["hits"]}/{s["positives"]} | {percent(s["recall"])} | {r["false_positives_per_image"]:.3f} |')
    lines+=['','전체 프레임·고유 인원·시간 창 검출률이 아니다. 영상별·크기별·파도 가림별 결과는 recall_metrics.json에 기록한다.',
        '파도 가림 여부를 판정하지 않은 정답은 가림 하위 지표에 넣지 않는다. 불확실 영역으로 제외된 사람의 검출 성능은 이 점수로 판단할 수 없다.']
    (out/'recall_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('39개 표본 재현율 계산 완료: recall_report.md / recall_metrics.json',flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='/workspace');p.add_argument('--output',default='/workspace/video_output');args=p.parse_args()
    root=Path(args.root);suite=load(root/'data/video_evaluation/suite.json')
    for v in suite['videos']:
        if digest(root/v['file'])!=v['sha256']:raise ValueError('평가 영상 변경')
    score_suite(root,Path(args.output),suite)


if __name__=='__main__':main()
