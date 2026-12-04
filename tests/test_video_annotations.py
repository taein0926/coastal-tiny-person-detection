import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_video_annotations import score, read_predictions, validate_ground_truth, score_suite, digest


def fixture():
    return dict(images=[dict(id=1,video_id='test',frame_index=0),dict(id=2,video_id='test',frame_index=2)],
        annotations=[dict(id=1,image_id=1,bbox=[10,10,8,8],water=True,wave_occluded=True),
                     dict(id=2,image_id=1,bbox=[50,50,30,40],water=False,wave_occluded=False),
                     dict(id=3,image_id=2,bbox=[20,20,12,12],water=True,wave_occluded=False)],
        exclusions=[dict(image_id=1,bbox=[100,100,30,30])])


class VideoMetricTests(unittest.TestCase):
    def test_missing_tiny_person_duplicate_fp_and_uncertain_region(self):
        gt=fixture()
        pred=[dict(image_id=1,bbox=[10,10,8,8],score=.9),
              dict(image_id=1,bbox=[10,10,8,8],score=.8),
              dict(image_id=1,bbox=[50,50,30,40],score=.9),
              dict(image_id=1,bbox=[105,105,5,5],score=.9)]
        result=score(gt,pred,.2,.3)
        self.assertEqual(result['person']['hits'],2)
        self.assertEqual(result['small_water_person']['recall'],.5)
        self.assertEqual(result['wave_occluded_water_person']['recall'],1)
        self.assertEqual(result['false_positives'],1)
        self.assertEqual(result['ignored_predictions'],1)
        self.assertEqual(result['false_positives_per_image'],.5)

    def test_fixed_threshold_excludes_low_scores_and_all_reject_is_valid(self):
        gt=fixture();pred=[dict(image_id=1,bbox=[10,10,8,8],score=.15)]
        self.assertEqual(score(gt,pred,.2,.3)['person']['hits'],0)
        self.assertEqual(score(gt,pred,.15,.3)['person']['hits'],1)
        self.assertEqual(score(gt,pred,1.000001,.3)['person']['hits'],0)

    def test_matching_iou_is_reported_separately(self):
        gt=fixture();pred=[dict(image_id=1,bbox=[13,10,8,8],score=.9)]
        self.assertEqual(score(gt,pred,.2,.3)['person']['hits'],1)
        self.assertEqual(score(gt,pred,.2,.5)['person']['hits'],0)

    def test_size_boundary_uses_original_box_area_and_unknown_water_is_excluded(self):
        gt=fixture();gt['annotations'][0]['bbox']=[10,10,20,20]
        gt['annotations'][2]['water']=None
        self.assertEqual(score(gt,[],.2,.3)['small_water_person']['positives'],0)
        self.assertIsNone(score(gt,[],.2,.3)['small_water_person']['recall'])

    def test_only_annotated_frames_are_scored_and_incomplete_video_is_rejected(self):
        video=dict(id='test',width=1920,height=1080,frames=3)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'predictions.jsonl'
            records=[dict(frame=0,boxes=[]),dict(frame=1,boxes=[[100,100,110,110,.9]]),dict(frame=2,boxes=[[20,20,32,32,.9]])]
            path.write_text(''.join(json.dumps(r)+'\n' for r in records))
            pred=read_predictions(path,video,fixture(),.2)
            self.assertEqual(len(pred),1)
            self.assertEqual(pred[0]['image_id'],2)
            path.write_text(''.join(json.dumps(r)+'\n' for r in records[:2]))
            with self.assertRaisesRegex(ValueError,'전체 프레임'):read_predictions(path,video,fixture(),.2)

    def test_duplicate_frame_and_invalid_predictions_are_rejected(self):
        video=dict(id='test',width=1920,height=1080,frames=2)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'predictions.jsonl'
            path.write_text('{"frame":0,"boxes":[]}\n{"frame":0,"boxes":[]}\n')
            with self.assertRaisesRegex(ValueError,'프레임'):read_predictions(path,video,fixture(),.2)
            path.write_text('{"frame":0,"boxes":[[10,10,9,20,0.9]]}\n')
            with self.assertRaisesRegex(ValueError,'좌표'):read_predictions(path,video,fixture(),.2)

    def test_ground_truth_hash_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'gt.json').write_text('{}')
            suite=dict(ground_truth=dict(file='gt.json',sha256='wrong'))
            with self.assertRaisesRegex(ValueError,'해시'):validate_ground_truth(root,suite)

    def test_suite_integration_writes_reports_and_rejects_threshold_change(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'out';out.mkdir()
            spec=root/'data/video_evaluation';spec.mkdir(parents=True)
            videos=[dict(id=str(i),frames=13,width=1920,height=1080,sha256='video'+str(i)) for i in range(3)]
            suite=dict(videos=videos,ground_truth=dict(sha256='gt'))
            (spec/'suite.json').write_text(json.dumps(suite))
            locked=dict(suite_sha256=digest(spec/'suite.json'),ground_truth_sha256='gt',
                thresholds=dict(public=.15,finetuned=.2),checkpoint_sha256=dict(public='p',finetuned='f'))
            (out/'locked_protocol.json').write_text(json.dumps(locked))
            gt=dict(info=dict(scope='합성 테스트 39개 표본',review_level='합성 테스트'),images=[],annotations=[],exclusions=[])
            for video in videos:
                dest=out/video['id'];dest.mkdir()
                (dest/'protocol.json').write_text(json.dumps(dict(input_sha256=video['sha256'],frames=13,score_by_model=locked['thresholds'])))
                (dest/'summary.json').write_text(json.dumps(dict(verified=True,models={m:dict(checkpoint_sha256=h) for m,h in locked['checkpoint_sha256'].items()})))
                for frame in range(13):
                    image_id=len(gt['images'])+1
                    gt['images'].append(dict(id=image_id,video_id=video['id'],frame_index=frame))
                    gt['annotations'].append(dict(id=image_id,image_id=image_id,bbox=[10,10,8,8],water=True,wave_occluded=True))
                for model in ['public','finetuned']:
                    records=[dict(frame=f,boxes=[] if model=='finetuned' and video['id']=='0' and f==0 else [[10,10,18,18,.18 if model=='public' else .9]]) for f in range(13)]
                    (dest/(model+'_predictions.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in records))
            result=score_suite(root,out,suite,gt)
            self.assertEqual(result['models']['public']['micro']['0.3']['small_water_person']['hits'],39)
            self.assertEqual(result['models']['finetuned']['micro']['0.3']['small_water_person']['hits'],38)
            self.assertTrue((out/'recall_report.md').is_file())
            protocol=json.loads((out/'0/protocol.json').read_text());protocol['score_by_model']['public']=.25
            (out/'0/protocol.json').write_text(json.dumps(protocol))
            with self.assertRaisesRegex(ValueError,'프로토콜'):score_suite(root,out,suite,gt)


if __name__=='__main__':unittest.main()
