#!/usr/bin/env python3
"""
pkl 파일들을 병합하고 평가하여 Acc 파일을 생성하는 스크립트
"""
import os
import os.path as osp
import sys
import pandas as pd
from pathlib import Path
from collections import defaultdict

# VLMEvalKit imports
from vlmeval.smp import load, dump, get_intermediate_file_path
from vlmeval.dataset import build_dataset

def merge_pkl_files(work_dir, dataset_name, world_size=8):
    """
    분산 실행된 pkl 파일들을 병합
    
    Args:
        work_dir: pkl 파일이 있는 디렉토리 (예: outputs/MODEL/T20260223_G2c25371d)
        dataset_name: 데이터셋 이름 (예: MMMU_DEV_VAL, MathVista_MINI 등)
        world_size: GPU 개수 (기본값 8)
    
    Returns:
        병합된 데이터 딕셔너리 {index: prediction}
    """
    print(f"\n{'='*80}")
    print(f"Merging pkl files for {dataset_name}")
    print(f"{'='*80}")
    
    data_all = {}
    found_files = []
    missing_files = []
    
    for i in range(world_size):
        # pkl 파일명 형식: {rank}{world_size}_{dataset_name}.pkl
        # 예: 08_MMMU_DEV_VAL.pkl (rank=0, world_size=8)
        pkl_file = osp.join(work_dir, f'{i}{world_size}_{dataset_name}.pkl')
        
        if osp.exists(pkl_file):
            try:
                data = load(pkl_file)
                data_all.update(data)
                found_files.append(pkl_file)
                print(f"✅ Loaded {osp.basename(pkl_file)}: {len(data)} samples")
            except Exception as e:
                print(f"❌ Error loading {osp.basename(pkl_file)}: {e}")
                missing_files.append(pkl_file)
        else:
            print(f"⚠️  Missing {osp.basename(pkl_file)}")
            missing_files.append(pkl_file)
    
    print(f"\nSummary:")
    print(f"  Found: {len(found_files)}/{world_size} files")
    print(f"  Total samples: {len(data_all)}")
    
    if missing_files:
        print(f"  ⚠️  Missing {len(missing_files)} files - evaluation may be incomplete")
    
    return data_all, found_files, missing_files


def evaluate_dataset(model_name, dataset_name, work_dir, judge_kwargs=None):
    """
    데이터셋을 평가하고 Acc 파일 생성
    
    Args:
        model_name: 모델 이름
        dataset_name: 데이터셋 이름
        work_dir: 작업 디렉토리
        judge_kwargs: judge 모델 설정
    """
    print(f"\n{'='*80}")
    print(f"Evaluating {model_name} on {dataset_name}")
    print(f"{'='*80}")
    
    try:
        # 데이터셋 빌드
        dataset = build_dataset(dataset_name)
        
        # pkl 파일 병합
        data_all, found_files, missing_files = merge_pkl_files(work_dir, dataset_name)
        
        if not data_all:
            print(f"❌ No data found for {dataset_name}")
            return None
        
        # 결과 파일 생성
        result_file = osp.join(osp.dirname(work_dir), f'{model_name}_{dataset_name}.xlsx')
        
        # 데이터셋의 원본 데이터와 병합
        data = dataset.data
        
        # 모든 index가 있는지 확인
        missing_indices = []
        for x in data['index']:
            if x not in data_all:
                missing_indices.append(x)
        
        if missing_indices:
            print(f"⚠️  Warning: {len(missing_indices)} samples missing from predictions")
            print(f"  Total expected: {len(data['index'])}, Got: {len(data_all)}")
        
        # prediction 컬럼 추가
        data['prediction'] = [str(data_all.get(x, '')) for x in data['index']]
        
        # 결과 파일 저장
        dump(data, result_file)
        print(f"✅ Saved result file: {result_file}")
        
        # 평가 실행
        if judge_kwargs is None:
            judge_kwargs = {
                'nproc': 4,
                'verbose': True,
            }
            
            # 데이터셋별 기본 judge 모델 설정
            if 'WeMath' in dataset_name or 'MME-Reasoning' in dataset_name:
                judge_kwargs['model'] = 'gpt-4o-mini'
            elif dataset_name in ['MathVista', 'MathVerse', 'MathVision', 'DynaMath', 'Dynamath']:
                judge_kwargs['model'] = 'gpt-4o-mini'
            elif dataset_name.startswith('MMMU'):
                judge_kwargs['model'] = 'chatgpt-0125'
            else:
                judge_kwargs['model'] = 'chatgpt-0125'
        
        print(f"\nEvaluating with judge model: {judge_kwargs.get('model', 'default')}")
        
        # evaluate 메서드 호출
        if hasattr(dataset, 'evaluate'):
            try:
                score = dataset.evaluate(result_file, **judge_kwargs)
                print(f"\n{'='*80}")
                print(f"Evaluation Results for {dataset_name}:")
                print(f"{'='*80}")
                print(score)
                print(f"{'='*80}\n")
                return score
            except Exception as e:
                print(f"❌ Evaluation failed: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                return None
        else:
            print(f"⚠️  Dataset {dataset_name} does not have evaluate method")
            return None
            
    except Exception as e:
        print(f"❌ Error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Merge pkl files and evaluate')
    parser.add_argument('--model', type=str, required=True, help='Model name')
    parser.add_argument('--work-dir', type=str, required=True, 
                       help='Work directory containing pkl files (e.g., outputs/MODEL/T20260223_G2c25371d)')
    parser.add_argument('--datasets', type=str, nargs='+', 
                       help='Dataset names to evaluate')
    parser.add_argument('--world-size', type=int, default=8, 
                       help='Number of GPUs used (default: 8)')
    parser.add_argument('--judge', type=str, default=None,
                       help='Judge model (e.g., gpt-4o-mini)')
    parser.add_argument('--nproc', type=int, default=4,
                       help='Number of processes for evaluation')
    
    args = parser.parse_args()
    
    # 작업 디렉토리 확인
    if not osp.exists(args.work_dir):
        print(f"❌ Work directory not found: {args.work_dir}")
        sys.exit(1)
    
    # 데이터셋 목록이 없으면 자동 감지
    if args.datasets is None:
        # pkl 파일에서 데이터셋 이름 추출
        pkl_files = [f for f in os.listdir(args.work_dir) if f.endswith('.pkl')]
        datasets = set()
        for f in pkl_files:
            # 파일명 형식: {rank}{world_size}_{dataset_name}.pkl
            parts = f.split('_', 1)
            if len(parts) == 2:
                dataset_name = parts[1].replace('.pkl', '')
                datasets.add(dataset_name)
        args.datasets = sorted(list(datasets))
        print(f"Auto-detected datasets: {args.datasets}")
    
    if not args.datasets:
        print("❌ No datasets found or specified")
        sys.exit(1)
    
    # Judge 설정
    judge_kwargs = {
        'nproc': args.nproc,
        'verbose': True,
    }
    if args.judge:
        judge_kwargs['model'] = args.judge
    
    # 각 데이터셋 평가
    results = {}
    for dataset_name in args.datasets:
        try:
            score = evaluate_dataset(
                model_name=args.model,
                dataset_name=dataset_name,
                work_dir=args.work_dir,
                judge_kwargs=judge_kwargs if args.judge else None
            )
            results[dataset_name] = score
        except Exception as e:
            print(f"❌ Failed to evaluate {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 요약 출력
    print(f"\n{'='*80}")
    print(f"EVALUATION SUMMARY")
    print(f"{'='*80}")
    for dataset_name, score in results.items():
        if score is not None:
            print(f"✅ {dataset_name}: Completed")
        else:
            print(f"❌ {dataset_name}: Failed")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
