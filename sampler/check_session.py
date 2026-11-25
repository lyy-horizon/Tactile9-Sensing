"""Read-only post-run timing/label audit. Never connects to hardware."""
import argparse
import csv
import json
import math
from pathlib import Path


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def audit(path, pilot=False):
    path = Path(path)
    meta = json.loads((path/'session.json').read_text(encoding='utf-8'))
    errors = []
    def require(condition, text):
        if not condition and text not in errors:errors.append(text)
    require(meta.get('outcome') == 'completed', 'Session did not complete normally')
    require(meta.get('raw_complete') is True, 'Continuous log not confirmed complete')
    events = sorted(read_rows(path/'motion_events.csv'), key=lambda r: (float(r['pc_timestamp']),int(r['event_id'])))
    confirmed = {}
    holding = {}
    ended = {}
    planner = None
    m114_seen = False
    for e in events:
        pid = e['point_id']
        t = float(e['pc_timestamp'])
        if e['event'] == 'command_send' and e['command'].startswith('G1 '):
            planner = None; m114_seen = False
        if e['event'] == 'planner_drained':planner = t
        if e['event'] == 'reply_receive' and e['command'] == 'M114' and e['reported_x_mm']:
            m114_seen = True
        if e['event'] in ('motion_complete','stationary_confirmed'):
            require(planner is not None and m114_seen, 'Completion without M400 and M114 evidence')
            if e['phase'] in ('loading','settling'):
                confirmed[pid] = t
                for axis in 'xyz':
                    require(bool(e['reported_'+axis+'_mm']) and
                            abs(float(e['reported_'+axis+'_mm'])-float(e['target_'+axis+'_mm'])) <= .03,
                            'Reported/target coordinate mismatch')
        if e['event'] == 'phase_change' and e['phase'] == 'holding':
            require(pid in confirmed and t-confirmed.get(pid,t) >= 2.999, 'Hold before completion + 3 s settling')
            holding[pid] = t
        if e['event'] == 'phase_change' and e['phase'] == 'transition':ended[pid] = t
    summaries = {r['point_id']:r for r in read_rows(path/'points.csv')}
    stats = {}
    count = gaps = 0
    last_t = last_seq = None
    phase_counts = {}
    trial_xy = {}
    for r in read_rows(path/'raw.csv'):
        count += 1
        t = float(r['pc_receive_timestamp']); seq = int(r['frame_seq'])
        require(t >= 0 and (last_t is None or t >= last_t), 'Host timestamps not monotonic')
        if last_seq is not None and ((seq-last_seq)&0xffffffff) != 1:gaps += 1
        last_t, last_seq = t, seq
        phase_counts[r['phase']] = phase_counts.get(r['phase'],0)+1
        require(r['session_id'] == meta['session_id'], 'Session ID mismatch')
        pid = r['point_id']
        valid = r['label_valid'] == '1'
        require(not valid or r['phase']=='holding', 'Valid depth label outside holding')
        require(valid or r['nominal_depth_mm']=='', 'Invalid frame has a nominal depth')
        if valid:
            require(r['frame_quality'] in ('valid','first_frame'), 'Bad frame has a valid label')
            require(abs(float(r['nominal_depth_mm'])-float(r['planned_depth_mm'])) < .00001, 'Nominal/planned depth mismatch')
            require(pid in holding and t >= holding.get(pid,t)-1e-8 and t <= ended.get(pid,t)+1e-8,
                    'Labeled frame outside hold event interval')
        if r['phase'] == 'holding':
            xy=(r['target_x_mm'],r['target_y_mm'])
            require(trial_xy.setdefault(r['trial_id'],xy)==xy, 'Trial XY changed during holds')
            s=stats.setdefault(pid,dict(n=0,first=seq,last=seq,sums=[0]*9,squares=[0]*9))
            s['n']+=1;s['last']=seq
            for i in range(9):
                value=int(r[f's{i+1}']);s['sums'][i]+=value;s['squares'][i]+=value*value
    require(count > 0, 'No raw frames')
    require(gaps == 0, 'Sequence gaps/resets detected; inspect raw frame_quality')
    require(count == meta.get('raw_frames_written'), 'Raw row count differs from metadata')
    require(set(stats)==set(summaries), 'Raw holds and summary point IDs differ')
    for pid,s in stats.items():
        summary=summaries.get(pid)
        if summary is None:continue
        require(summary['quality']=='valid', 'Summary contains invalid/cancelled holds')
        require(s['n']==int(summary['frames']) and s['first']==int(summary['first_seq']) and s['last']==int(summary['last_seq']),
                'Summary frame range/count differs from continuous raw')
        require(pid in ended and pid in holding and ended[pid]-holding[pid]>=5.999, 'Hold shorter than 6 s')
        for i in range(9):
            mean=s['sums'][i]/s['n']
            std=math.sqrt(max(0,s['squares'][i]/s['n']-mean*mean))
            require(abs(mean-float(summary[f's{i+1}_mean'])) < 1e-6, 'Summary mean differs from raw')
            require(abs(std-float(summary[f's{i+1}_std'])) < 1e-4, 'Summary std differs from raw')
    if pilot:
        require(len(summaries)==6 and len(trial_xy)==2, 'Pilot should have 6 holds and 2 trials')
        require(all(float(r['dx_mm'])==0 and float(r['dy_mm'])==0 for r in summaries.values()),
                'Pilot should use center XY')
    return dict(passed=not errors, errors=errors, raw_frames=count, sequence_gaps=gaps,
                holds=len(stats), trials=len(trial_xy), phases=phase_counts,
                physical_arrival_verified=False,
                note='Software timing/label audit only; inspect real M400 completion and probe movement during pilot.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session_directory')
    parser.add_argument('--pilot', action='store_true')
    args=parser.parse_args()
    try:
        result=audit(args.session_directory,args.pilot)
    except Exception as exc:
        result={'passed':False,'errors':[repr(exc)]}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(0 if result['passed'] else 2)
