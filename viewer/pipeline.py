from collections import deque
import csv,datetime as dt,json,os,queue,threading,time
from pathlib import Path
import numpy as np
from viewer_legacy import Serial,parse_frame

class Average:
    def __init__(self,size=5):self.reset(size)
    def reset(self,size):
        if size not in (3,5,10):raise ValueError('窗口只能为 3/5/10')
        self.size=size;self.rows=deque(maxlen=size)
    def push(self,values):
        a=np.asarray(values,dtype=float)
        if a.shape!=(9,) or not np.isfinite(a).all():raise ValueError('无效九路数据')
        self.rows.append(a)
        return np.mean(self.rows,axis=0) if len(self.rows)==self.size else None

class Contact:
    def __init__(self):self.reset()
    def reset(self):self.state='未接触';self.on=0;self.off=0;self.segment=0
    def update(self,strength):
        # Start above original threshold for 3 frames; end below 0.7 for 3 frames.
        # Releasing never draws; recovery starts a new segment to avoid bridging gaps.
        if self.state=='接触中' and strength<=1:
            self.state='释放中';self.off=0
        if self.state=='接触中':return self.state,True
        if strength>1:
            self.on+=1;self.off=0
            if self.on>=3:
                self.segment+=1;self.state='接触中';self.on=0
                return self.state,True
        else:
            self.on=0
            if strength<.7:
                self.off+=1
                if self.off>=3:self.state='未接触'
            else:self.off=0
        return self.state,False

FIELDS=['pc_time','pc_monotonic_s','seq','t_ms']+[f's{i}_raw' for i in range(1,10)]+[f's{i}_avg' for i in range(1,10)]+['contact_state','pred_x_mm','pred_y_mm','pred_depth_mm','window_size','segment_id','prediction_status']

class Recorder:
    def __init__(self, folder, metadata):

        # 自动创建 data 文件夹
        root = Path(folder)
        root.mkdir(parents=True, exist_ok=True)

        # 自动分配连续编号
        index = 1
        while True:
            run_dir = root / f"run_{index:03d}"
            try:
                run_dir.mkdir()
                break
            except FileExistsError:
                index += 1

        self.path = run_dir

        # 保存元数据
        (self.path / 'metadata.json').write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding='utf-8'
        )
        self.q=queue.Queue(20000);self.done=threading.Event();self.error=None
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    def put(self,row):
        if self.error:raise RuntimeError(self.error)
        try:self.q.put_nowait(row)
        except queue.Full:raise RuntimeError('记录队列已满，停止采集；记录不完整')
    def run(self):
        try:
            with (self.path/'raw.csv').open('x',encoding='utf-8',newline='') as a,(self.path/'predictions.csv').open('x',encoding='utf-8-sig',newline='') as b:
                wa=csv.writer(a);wb=csv.DictWriter(b,fieldnames=FIELDS)
                wa.writerow(['pc_time','seq','t_ms']+[f's{i}' for i in range(1,10)]);wb.writeheader();last=0
                while not self.done.is_set() or not self.q.empty():
                    try:r=self.q.get(timeout=.1)
                    except queue.Empty:r=None
                    if r:
                        wa.writerow([r['pc_time'],r['seq'],r['t_ms']]+[r[f's{i}_raw'] for i in range(1,10)]);wb.writerow(r)
                    if time.monotonic()-last>1:
                        for f in (a,b):f.flush();os.fsync(f.fileno())
                        last=time.monotonic()
                for f in (a,b):f.flush();os.fsync(f.fileno())
        except Exception as e:self.error=str(e)
    def close(self):
        self.done.set();self.thread.join(5)
        if self.thread.is_alive():self.error='写盘未结束，数据可能不完整'
        (self.path/'recording_status.json').write_text(json.dumps({'complete':not self.error,'error':self.error}),encoding='utf-8')
        if self.error:raise RuntimeError(self.error)

class Engine:
    def __init__(self,predictor,serial_factory=Serial):
        self.predictor=predictor;self.serial_factory=serial_factory
        self.input=queue.Queue(5000);self.ui=queue.Queue(5000);self.commands=queue.Queue()
        self.stop=threading.Event();self.reader=None;self.processor=None;self.error=None;self.last_receive=0
        self.recording=None;self.generation=0;self.frame_count=0;self.arrivals=deque(maxlen=100)
    def start(self,port):
        self.stop.clear();self.reader=threading.Thread(target=self.receive,args=(port,),daemon=True)
        self.processor=threading.Thread(target=self.process,daemon=True);self.processor.start();self.reader.start()
    def emit(self,kind,payload):
        try:self.ui.put_nowait((kind,payload))
        except queue.Full:self.error='界面处理积压，已停止采集';self.stop.set()
    def receive(self,port):
        serial=None;buf=b'';started=time.monotonic()
        try:
            serial=self.serial_factory(port)
            while not self.stop.is_set():
                chunk=serial.read()
                if self.stop.is_set():break
                buf+=chunk
                if len(buf)>65536:raise RuntimeError('异常串口数据长度')
                while b'\n' in buf:
                    line,buf=buf.split(b'\n',1);frame=parse_frame(line)
                    if frame is None:
                        if line.strip() and not line.startswith(b'seq,t_ms,'):
                            self.input.put_nowait(('fault','异常数据帧'))
                        continue
                    now=time.monotonic();self.last_receive=now
                    self.frame_count+=1;self.arrivals.append(now)
                    self.input.put_nowait(('frame',(now,dt.datetime.now().astimezone().isoformat(),frame)))
                if time.monotonic()-(self.last_receive or started)>1:raise RuntimeError('串口数据停更超过 1 秒')
        except Exception as e:self.error=str(e);self.stop.set()
        finally:
            if serial:serial.close()
    def reset(self,avg,contact,size):
        avg.reset(size);contact.reset();self.generation+=1
    def process(self):
        avg=Average();contact=Contact();last=None
        try:
            while not self.stop.is_set() or not self.input.empty():
                while not self.commands.empty():
                    cmd,arg=self.commands.get_nowait()
                    if cmd=='window':self.reset(avg,contact,arg)
                    elif cmd=='clear':self.reset(avg,contact,avg.size);self.emit('clear',None)
                    elif cmd=='record':
                        if self.recording:self.recording.close();self.recording=None;self.emit('record',None)
                        else:
                            self.recording=Recorder(arg,{'model':str(self.predictor.path),'model_sha256':self.predictor.sha256,'device':'cpu','contact_on':1,'contact_off':.7,'confirm_frames':3,'clock':'pc_monotonic_s is host monotonic receive time; t_ms is independent STM32 time'})
                            self.emit('record',str(self.recording.path))
                try:kind,item=self.input.get(timeout=.05)
                except queue.Empty:continue
                if kind=='fault':
                    self.reset(avg,contact,avg.size);self.emit('status',item);continue
                now,wall,v=item
                if not self.stop.is_set() and time.monotonic()-now>.5:raise RuntimeError('推理积压超过 0.5 秒，停止而非绘制旧坐标')
                if last and (((v[0]-last[0])&0xffffffff)!=1 or not 0<((v[1]-last[1])&0xffffffff)<=250 or now-last[2]>.5):
                    self.reset(avg,contact,avg.size);self.emit('status','序号/时间不连续，重新填充窗口')
                duplicate=last is not None and v[0]==last[0]
                last=(v[0],v[1],now)
                filtered=avg.push(v[2:]) if not duplicate else None
                pred=None;state='未接触';status='窗口填充中'
                if filtered is not None and not self.stop.is_set():
                    state,draw=contact.update(self.predictor.strength(filtered))
                    status='信号不足或接触确认中'
                    if draw:
                        pred=self.predictor.predict(filtered)
                        if pred is not None:status='有效预测'
                row=dict(pc_time=wall,pc_monotonic_s=now,seq=v[0],t_ms=v[1],contact_state=state,window_size=avg.size,segment_id=f'{self.generation}:{contact.segment}' if pred is not None else '',prediction_status=status)
                row.update({f's{i+1}_raw':x for i,x in enumerate(v[2:])})
                row.update({f's{i+1}_avg':float(filtered[i]) if filtered is not None else '' for i in range(9)})
                row.update(dict(zip(['pred_x_mm','pred_y_mm','pred_depth_mm'],pred if pred is not None else ['']*3)))
                if self.stop.is_set():row.update(contact_state='串口断开或数据异常',prediction_status='停止后的尾帧，仅保留数据')
                if self.recording:self.recording.put(row)
                self.emit('frame',row)
        except Exception as e:self.error=str(e);self.stop.set()
        finally:
            if self.recording:
                try:self.recording.close()
                except Exception as e:self.error=str(e)
                if self.error:
                    (self.recording.path/'recording_status.json').write_text(json.dumps({'complete':False,'error':self.error}),encoding='utf-8')
                self.recording=None
            self.emit('closed',self.error or '已断开')
    def disconnect(self):self.stop.set()
    def alive(self):return any(t and t.is_alive() for t in (self.reader,self.processor))
    def fps(self):
        a=list(self.arrivals)
        return (len(a)-1)/(a[-1]-a[0]) if len(a)>1 and a[-1]>a[0] and time.monotonic()-a[-1]<1 else 0
