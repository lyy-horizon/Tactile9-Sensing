"""Desktop operator interface. Opening the app never connects or moves hardware."""
import csv
from dataclasses import asdict
import datetime as dt
import json
import os
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox
import traceback

from sampling_core import (CX, CY, SURFACE, SAFE, TRANSFER_Z, SAME_POINT_Z, MAX_DEPTH, LIMIT, ROOT, Calibration, Plan, Printer,
                           Sensor, Recorder, capture, run_plan, finite)
from win_serial import Serial, ports


class App:
    def __init__(self, root):
        self.root = root
        self.printer = self.sensor = None
        self.busy = False
        self.worker = None
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.data = ROOT/'data'
        self.data.mkdir(exist_ok=True)
        self.session_log = (self.data/('connection_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S')+'.log')).open('a',encoding='utf-8')
        self.position = None
        self.calibration = Calibration()
        self.calibration_file = ROOT/'calibration.json'
        self.calibration_warning = ''
        if self.calibration_file.exists():
            try:
                saved = json.loads(self.calibration_file.read_text(encoding='utf-8'))
                self.calibration = Calibration(**saved['calibration']).validate()
            except Exception as exc:
                self.calibration_warning = '校准文件无效，已使用默认值：'+str(exc)
        self.armed = tk.BooleanVar(value=False)
        root.title('XYZ 触觉采样台 v1.1.0 | 连接 · 定位 · 固定 Y 采样')
        root.geometry('1120x820')
        root.minsize(1000,760)
        root.configure(bg='#eef2f7')
        style=ttk.Style(); style.theme_use('clam')
        style.configure('TButton', padding=(10,6),font=('Microsoft YaHei UI',10))
        style.configure('TLabel',font=('Microsoft YaHei UI',10))
        style.configure('TLabelframe.Label',font=('Microsoft YaHei UI',11,'bold'))
        head=tk.Frame(root,bg='#142b44',padx=22,pady=14);head.pack(fill='x')
        tk.Label(head,text='XYZ / TACTILE',font=('Segoe UI',22,'bold'),bg='#142b44',fg='white').pack(side='left')
        self.header_text=tk.StringVar()
        tk.Label(head,textvariable=self.header_text,bg='#142b44',fg='#b9d5eb',font=('Microsoft YaHei UI',11)).pack(side='right')
        conn=ttk.LabelFrame(root,text='1  连接设备',padding=10);conn.pack(fill='x',padx=16,pady=(10,5))
        self.pp=tk.StringVar(value='COM6');self.sp=tk.StringVar(value='COM8');self.baud=tk.StringVar(value='250000')
        ttk.Label(conn,text='打印机').grid(row=0,column=0)
        self.pcombo=ttk.Combobox(conn,textvariable=self.pp,width=9);self.pcombo.grid(row=0,column=1,padx=5)
        ttk.Combobox(conn,textvariable=self.baud,values=['250000','115200'],width=9,state='readonly').grid(row=0,column=2,padx=5)
        ttk.Button(conn,text='连接打印机',command=self.connect_printer).grid(row=0,column=3,padx=5)
        ttk.Label(conn,text='九路传感器').grid(row=0,column=4,padx=(20,0))
        self.scombo=ttk.Combobox(conn,textvariable=self.sp,width=9);self.scombo.grid(row=0,column=5,padx=5)
        ttk.Button(conn,text='连接传感器',command=self.connect_sensor).grid(row=0,column=6,padx=5)
        ttk.Button(conn,text='刷新',command=self.refresh).grid(row=0,column=7,padx=5)
        ttk.Button(conn,text='断开设备',command=self.disconnect).grid(row=0,column=8,padx=5)
        ttk.Label(conn,text='连接前，在 Repetier 点击“断开”，在原九路采集窗口也断开串口。新连接可能使打印机复位。').grid(row=1,column=0,columnspan=9,sticky='w',pady=(8,0))
        loc=ttk.LabelFrame(root,text='2  核对坐标与点动',padding=10);loc.pack(fill='x',padx=16,pady=5)
        self.pos_text=tk.StringVar(value='X —     Y —     Z —     / 未建立坐标基准')
        ttk.Label(loc,textvariable=self.pos_text,font=('Consolas',17,'bold')).grid(row=0,column=0,columnspan=5,sticky='w')
        ttk.Button(loc,text='查询坐标 / 限位',command=self.query).grid(row=0,column=5,padx=8)
        ttk.Button(loc,text='恢复已知位置坐标',command=self.restore_reference).grid(row=0,column=6,columnspan=2,padx=5)
        ttk.Checkbutton(loc,text='已核对实物：坐标基准仍有效，轴运动路径无遮挡',variable=self.armed,command=self.arm).grid(row=1,column=0,columnspan=6,sticky='w',pady=8)
        self.jog_step=tk.StringVar(value='0.1')
        ttk.Label(loc,text='点动步长 mm').grid(row=2,column=0,sticky='w')
        ttk.Combobox(loc,textvariable=self.jog_step,values=['0.01','0.1','1','5'],state='readonly',width=7).grid(row=2,column=1)
        for i,(axis,sign) in enumerate([('X',-1),('X',1),('Y',-1),('Y',1),('Z',-1),('Z',1)]):
            ttk.Button(loc,text=axis+(' −' if sign<0 else ' +'),command=lambda a=axis,s=sign:self.jog(a,s)).grid(row=2,column=2+i,padx=3)
        ttk.Button(loc,text='抬至 Z=41',command=self.retract).grid(row=3,column=0,columnspan=2,sticky='we',pady=6)
        ttk.Button(loc,text='中心上方 Z=25',command=self.center).grid(row=3,column=2,columnspan=2,sticky='we',padx=3)
        ttk.Button(loc,text='保存当前坐标标记',command=self.bookmark).grid(row=3,column=4,columnspan=2,sticky='we',padx=3)
        ttk.Button(loc,text='记录当前点（不移动）',command=self.manual_capture).grid(row=3,column=6,columnspan=2,sticky='we',padx=3)
        self.bounds_text=tk.StringVar()
        ttk.Label(loc,textvariable=self.bounds_text).grid(row=4,column=0,columnspan=8,sticky='w')
        ttk.Button(loc,text='调整中心 / 表面倾斜',command=self.edit_calibration).grid(row=5,column=0,columnspan=3,sticky='we',pady=4)
        ttk.Label(loc,text='只修改采样参考；不移动、不归零、不修改固件坐标。').grid(row=5,column=3,columnspan=5,sticky='w')
        self.update_calibration_labels()
        plan=ttk.LabelFrame(root,text='3  固定 Y 的 X–Z 采样',padding=10);plan.pack(fill='x',padx=16,pady=5)
        self.fields={}
        specs=[('x_start','X起点偏移','-15'),('x_end','X终点偏移','15'),('step','X步距','3'),('y_offset','Y固定偏移','0'),('depths','下压深度 mm','0,0.25,0.5'),('settle','停稳秒','0.5'),('duration','采集秒','1')]
        for i,(key,label,value) in enumerate(specs):
            ttk.Label(plan,text=label).grid(row=0,column=i,padx=7,sticky='w')
            var=tk.StringVar(value=value);self.fields[key]=var
            ttk.Entry(plan,textvariable=var,width=17 if key=='depths' else 10).grid(row=1,column=i,padx=7,pady=5)
        row=ttk.Frame(plan);row.grid(row=2,column=0,columnspan=7,sticky='we',pady=5)
        ttk.Button(row,text='预览并保存采样计划',command=self.preview).pack(side='left')
        ttk.Button(row,text='开始自动采样',command=self.start).pack(side='left',padx=8)
        ttk.Button(row,text='停止并抬起',command=self.request_stop).pack(side='left',padx=8)
        tk.Button(row,text='紧急停止 M112',command=self.emergency,bg='#b92b3a',fg='white',font=('Microsoft YaHei UI',10,'bold'),padx=12,pady=5).pack(side='right')
        ttk.Label(plan,text='下压 0～10 mm；同点换深度 Z=20，换 XY Z=25，结束 Z=41。碰撞时直接切断电源。').grid(row=3,column=0,columnspan=7,sticky='w')
        self.sensor_text=tk.StringVar(value='S1～S9：等待连接')
        ttk.Label(root,textvariable=self.sensor_text,font=('Consolas',12)).pack(fill='x',padx=24,pady=7)
        self.status=tk.StringVar(value='就绪 · 尚未连接或运动；采样参数只是预设，须现场核对')
        ttk.Label(root,textvariable=self.status,foreground='#125c87',wraplength=1050).pack(fill='x',padx=24)
        foot=ttk.Frame(root);foot.pack(fill='x',padx=16,pady=(0,10))
        ttk.Button(foot,text='打开数据文件夹',command=lambda:os.startfile(self.data)).pack(side='right')
        ttk.Label(foot,text='每次采样独立保存 raw.csv、points.csv、session.json；断线 / 急停后需重新核对坐标。').pack(side='left')
        self.log_box=tk.Text(root,height=4,font=('Consolas',10),bg='#142333',fg='#cfe2f1',state='disabled')
        self.log_box.pack(fill='both',expand=True,padx=16,pady=(8,10))
        self.refresh();self.tick_id=root.after(100,self.tick);root.protocol('WM_DELETE_WINDOW',self.close)
        if self.calibration_warning:self.status.set(self.calibration_warning)

    def log(self,s):
        self.events.put(('log',s))

    def refresh(self):
        try:
            items=ports();self.pcombo['values']=items;self.scombo['values']=items
        except Exception as e:
            self.status.set(str(e))

    def task(self,name,fn):
        if self.busy:
            messagebox.showinfo('正在执行','请等待当前操作完成；需要中止时点击停止或急停。');return
        self.busy=True;self.stop.clear();self.status.set(name)
        def work():
            try:
                result=fn()
                self.events.put(('done',name+('：'+str(result) if result else '：完成')))
            except Exception as e:
                self.events.put(('error',str(e)))
                self.log(traceback.format_exc())
            finally:
                self.events.put(('idle',None))
        self.worker=threading.Thread(target=work,daemon=True);self.worker.start()

    def connect_printer(self):
        if self.printer:
            messagebox.showinfo('已连接','请先断开设备再重新连接');return
        port=self.pp.get().strip().upper();baud=int(self.baud.get())
        if port==self.sp.get().strip().upper():
            messagebox.showerror('端口冲突','打印机和传感器必须使用不同端口');return
        self.armed.set(False)
        def work():
            ser=Serial(port,baud,dtr=False)
            try:
                startup_text=''
                until=time.monotonic()+2.5
                while time.monotonic()<until:
                    startup=ser.read()
                    if startup:
                        chunk=startup.decode('ascii','replace')
                        startup_text+=chunk
                        self.log('启动：'+chunk)
                p=Printer(ser,self.log,self.calibration)
                pos=p.identify()
                self.printer=p
                self.events.put(('position',pos))
                if all(abs(pos[k])<.001 for k in 'XYZ'):
                    return '通信成功，但 XYZ 均为 0；坐标基准可能因复位丢失。保持运动锁定，先恢复基准。'
                if 'start' in startup_text.lower():
                    return '通信成功；检测到主板启动信息，必须重新核实坐标基准后才能移动。'
                return '已识别 Marlin；请核对实物坐标后勾选坐标基准'
            except Exception:
                ser.close();raise
        self.task('连接打印机',work)

    def connect_sensor(self):
        if self.sensor:
            messagebox.showinfo('已连接','请先断开设备再重新连接');return
        port=self.sp.get().strip().upper()
        if port==self.pp.get().strip().upper():
            messagebox.showerror('端口冲突','两设备不可使用相同端口');return
        def work():
            sensor=Sensor(Serial(port,115200,dtr=True))
            until=time.monotonic()+4
            while time.monotonic()<until:
                if sensor.error:break
                if sensor.latest:
                    sensor.check();self.sensor=sensor
                    return '收到有效九路原始数据'
                time.sleep(.05)
            sensor.close();raise RuntimeError('4 秒内未收到有效九路数据：'+str(sensor.error or '请检查 USB / DTR / 端口'))
        self.task('连接传感器',work)

    def require(self,sensor=False):
        if not self.printer or not self.printer.valid:
            raise RuntimeError('请先连接打印机')
        if not self.armed.get():
            raise RuntimeError('请核对实物位置与返回坐标，再勾选坐标基准')
        if sensor and not self.sensor:
            raise RuntimeError('请先连接九路传感器')

    def update_calibration_labels(self):
        c=self.calibration;b=c.xy_bounds()
        self.header_text.set(f'中点 {c.cx:.2f} / {c.cy:.2f} / {c.surface:.2f} mm    换点 Z=25')
        self.bounds_text.set(f'X {b["X"][0]:.2f}～{b["X"][1]:.2f}；Y {b["Y"][0]:.2f}～{b["Y"][1]:.2f}；Z 下限=局部表面−10，上限=41 mm。')

    def validate_position(self,pos):
        try:self.calibration.check_position(pos,.03)
        except ValueError as exc:
            raise RuntimeError('固件坐标超出当前实验范围；请核对实物与坐标基准。') from exc

    def edit_calibration(self):
        if self.busy:
            messagebox.showinfo('正在执行','请等待当前操作完成');return
        win=tk.Toplevel(self.root);win.title('调整采样中心与表面模型');win.geometry('730x520')
        win.transient(self.root);win.grab_set()
        ttk.Label(win,text='中心 Z 是轻触硅胶表面的几何高度，不是九路传感器首次有响应的高度。\n倾斜补偿：局部表面 Z = 中心 Z + X斜率×X偏移 + Y斜率×Y偏移。',wraplength=690).pack(padx=16,pady=12,anchor='w')
        entries={};grid=ttk.Frame(win);grid.pack(padx=16,anchor='w')
        labels=[('cx','中心 X / mm'),('cy','中心 Y / mm'),('surface','中心表面 Z / mm'),
                ('slope_x','X 斜率 / mm每mm'),('slope_y','Y 斜率 / mm每mm')]
        for i,(key,label) in enumerate(labels):
            ttk.Label(grid,text=label).grid(row=i,column=0,sticky='w',pady=5)
            entries[key]=tk.StringVar(value=str(getattr(self.calibration,key)))
            ttk.Entry(grid,textvariable=entries[key],width=20).grid(row=i,column=1,padx=16)
        ttk.Label(win,text='未测量倾斜时，两个斜率填 0。固定 Y 先量左右两点的表面 Z：\nX斜率=(右表面Z−左表面Z)/(右X−左X)。此模型不能补偿局部凹凸。\n中心改变后，XY 范围仍限制在原已确认区域内；不会扩大横移范围。',wraplength=690).pack(padx=16,pady=10,anchor='w')
        def read_current():
            if not self.printer or not self.printer.valid:
                messagebox.showerror('未连接','请先连接并查询打印机',parent=win);return
            def work():
                pos=self.printer.get_position()
                self.events.put(('position',pos))
                self.events.put(('calibration_read',(win,entries,pos)))
            self.task('读取当前坐标到校准框',work)
        ttk.Button(win,text='读取当前位置填入中心 XYZ（先手动轻触表面）',command=read_current).pack(padx=16,anchor='w')
        confirmed=tk.BooleanVar(value=False)
        ttk.Checkbutton(win,text='已确认中心是几何表面位置，Z=20 已脱离硅胶，Z=25 换点路径无遮挡',variable=confirmed).pack(padx=16,pady=12,anchor='w')
        def apply():
            try:
                if self.busy:raise ValueError('请等待当前操作完成')
                if not confirmed.get():raise ValueError('请先现场核对表面与抬升高度')
                calibration=Calibration(**{k:finite(v.get()) for k,v in entries.items()}).validate()
                record={'calibration':asdict(calibration),'saved_at':dt.datetime.now().astimezone().isoformat(),
                        'source':'operator_confirmed_surface','physical_homing_performed':False}
                temp=self.calibration_file.with_suffix('.json.tmp')
                temp.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
                temp.replace(self.calibration_file)
                self.calibration=calibration
                if self.printer:self.printer.calibration=calibration
                self.armed.set(False);self.update_calibration_labels()
                self.status.set('中心与表面模型已保存；请核对坐标并重新勾选运动许可，再重新预览计划')
                self.log('更新采样校准：'+json.dumps(record,ensure_ascii=False));win.destroy()
            except Exception as exc:messagebox.showerror('无法保存校准',str(exc),parent=win)
        ttk.Button(win,text='保存校准（不移动）',command=apply).pack(pady=6)

    def restore_reference(self):
        if self.busy:
            messagebox.showinfo('正在执行','请等待当前操作完成');return
        if not self.printer or not self.printer.valid:
            messagebox.showerror('未连接','请先连接打印机，此时可以显示零坐标');return
        self.armed.set(False)
        win=tk.Toplevel(self.root);win.title('恢复已知位置 · 不执行机械归零');win.geometry('650x365')
        win.transient(self.root)
        ttk.Label(win,text='只适用于：当前位置确实已知，且没有移动、手推、失步或断电滑落。\n输入触头现在所在位置的绝对坐标。不要输入目标位置，也不要凭猜测填写。',wraplength=610).pack(padx=18,pady=14,anchor='w')
        ttk.Label(win,text='采样中心表面高度与触头当前高度用途不同。此处仅填写已知的实际当前位置。',wraplength=610).pack(padx=18,anchor='w')
        row=ttk.Frame(win);row.pack(pady=18)
        entries={}
        for i,k in enumerate('XYZ'):
            ttk.Label(row,text=k+' mm').grid(row=0,column=2*i,padx=4)
            entries[k]=tk.StringVar(value='')
            ttk.Entry(row,textvariable=entries[k],width=12).grid(row=0,column=2*i+1,padx=5)
        confirmed=tk.BooleanVar(value=False)
        ttk.Checkbutton(win,text='我已核对实际位置，确认输入的是当前位置，触头没有移动或滑落',variable=confirmed).pack(padx=18,anchor='w',pady=8)
        ttk.Label(win,text='此操作只重新赋予坐标（G92），不会回原点，也不能证明硬件限位正常。\n完成后仍需核对坐标并勾选主窗口的运动许可。',wraplength=610).pack(padx=18,anchor='w',pady=8)
        def apply():
            try:
                if self.busy:raise RuntimeError('主窗口正在执行其他操作')
                if not confirmed.get():raise ValueError('请先核对实物并确认实际位置')
                target={k:finite(v.get()) for k,v in entries.items()}
                self.validate_position(target)
            except Exception as exc:
                messagebox.showerror('不能恢复',str(exc),parent=win);return
            details='，'.join(f'{k}={target[k]:.3f}' for k in 'XYZ')
            if not messagebox.askokcancel('确认实际当前位置',f'将当前物理位置标记为：\n{details} mm\n\n不会移动触头。坐标错误会导致后续运动错误。',parent=win):return
            win.destroy()
            def work():
                pos=self.printer.restore_known_position(target,operator_confirmed=True)
                self.events.put(('position',pos))
                return '当前位置坐标已恢复（未执行机械归零），请再次核对后勾选运动许可'
            self.task('恢复坐标基准',work)
        ttk.Button(win,text='确认当前位置并恢复坐标',command=apply).pack(pady=10)

    def fresh(self):
        pos=self.printer.get_position();self.validate_position(pos)
        self.events.put(('position',pos));return pos

    def arm(self):
        if not self.armed.get():return
        try:
            if self.busy:raise RuntimeError('请等待操作完成后核对坐标')
            if not self.printer or not self.position:raise RuntimeError('请先连接并读取坐标')
            self.validate_position(self.position)
            self.status.set('坐标基准已由操作者核对；运动仍限制在已确认区域内')
        except Exception as e:
            self.armed.set(False);messagebox.showerror('无法建立坐标基准',str(e))

    def query(self):
        def work():
            if not self.printer:raise RuntimeError('请先连接打印机')
            self.printer.command('M119')
            pos=self.printer.get_position();self.events.put(('position',pos))
        self.task('查询位置与限位',work)

    def motion(self,name,fn):
        try:self.require()
        except Exception as e:messagebox.showerror('尚不能运动',str(e));return
        def work():
            self.fresh()
            fn()
            if self.stop.is_set() and self.printer.valid:
                self.printer.move(Z=SAFE)
            self.events.put(('position',self.printer.position))
        self.task(name,work)

    def jog(self,axis,sign):
        delta=finite(self.jog_step.get())*sign
        def work():
            target=self.printer.position[axis]+delta
            if axis in 'XY':
                low,high=self.calibration.xy_bounds()[axis]
                if not low <= target <= high:raise ValueError('点动目标超出已确认范围')
                self.printer.move(Z=TRANSFER_Z)
                if self.stop.is_set():return
            self.printer.move(**{axis:target})
        self.motion('点动 '+axis,work)

    def retract(self):
        self.motion('抬到安全高度',lambda:self.printer.move(Z=SAFE))

    def center(self):
        def work():
            self.printer.move(Z=TRANSFER_Z)
            if not self.stop.is_set():self.printer.move(X=self.calibration.cx,Y=self.calibration.cy)
        self.motion('移动到中心上方',work)

    def bookmark(self):
        def work():
            if not self.printer:raise RuntimeError('请先连接打印机')
            pos=self.printer.get_position();self.events.put(('position',pos))
            file=self.data/'coordinate_marks.csv';exists=file.exists()
            with file.open('a',newline='',encoding='utf-8-sig') as f:
                w=csv.writer(f)
                if not exists:w.writerow(['host_time','x_mm','y_mm','z_mm'])
                w.writerow([dt.datetime.now().astimezone().isoformat(),pos['X'],pos['Y'],pos['Z']])
            return str(file)
        self.task('保存坐标标记',work)

    def get_plan(self):
        args={k:finite(v.get()) for k,v in self.fields.items() if k!='depths'}
        args['depths']=tuple(finite(v.strip()) for v in self.fields['depths'].get().replace('，',',').split(','))
        plan=Plan(**args,calibration=self.calibration);plan.points();return plan

    def preview(self):
        try:
            plan=self.get_plan();pts=plan.points()
            file=self.data/('plan_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.csv')
            with file.open('x',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=list(pts[0]));w.writeheader();w.writerows(pts)
            self.status.set(f'计划共 {len(pts)} 点；固定 Y={pts[0]["Y"]:.2f}；已保存 {file.name}')
            win=tk.Toplevel(self.root);win.title('采样计划预览（只预览，不运动）');win.geometry('700x460')
            cols=['point_id','dx','depth','X','Y','Z'];tree=ttk.Treeview(win,columns=cols,show='headings')
            for c in cols:tree.heading(c,text=c);tree.column(c,width=95,anchor='center')
            for p in pts:tree.insert('', 'end', values=[p[c] for c in cols])
            tree.pack(fill='both',expand=True)
            ttk.Label(win,text='换点 Z=25；同点换深度 Z=20；结束 Z=41；各点表面高度按当前校准计算。').pack(pady=8)
        except Exception as e:messagebox.showerror('参数错误',str(e))

    def metadata(self,mode,plan=None):
        return {'mode':mode,'center':[self.calibration.cx,self.calibration.cy,self.calibration.surface], 'calibration':asdict(self.calibration), 'transfer_z_mm':TRANSFER_Z,'safe_z_mm':SAFE,'xy_half_range_mm':LIMIT,
                'same_xy_retract_z_mm':SAME_POINT_Z,'max_depth_mm':MAX_DEPTH,
                'coordinate_reference': self.printer.reference if self.printer else None,
                'printer_port':self.pp.get(),'baud':self.baud.get(),'sensor_port':self.sp.get(),
                'plan':asdict(plan) if plan else None,'created_at':dt.datetime.now().astimezone().isoformat()}

    def start(self):
        try:self.require(sensor=True);plan=self.get_plan();metadata=self.metadata('fixed_y',plan)
        except Exception as e:messagebox.showerror('尚不能采样',str(e));return
        pts=plan.points()
        if not messagebox.askokcancel('执行采样',f'共 {len(pts)} 点，Y={pts[0]["Y"]:.2f} mm，最大下压 {max(plan.depths):.2f} mm。\n换点 Z=25，同点换深度 Z=20，结束 Z=41。\n确认硅胶及导线已固定，并已核对坐标？'):
            return
        def work():
            self.fresh();self.sensor.check()
            recorder=Recorder(self.data,metadata)
            self.log('记录目录：'+str(recorder.path))
            def progress(i,n,pos):
                self.events.put(('position',pos));self.events.put(('progress',f'采样 {i}/{n}（{i/n:.0%}）'))
            outcome=run_plan(self.printer,self.sensor,plan,recorder,self.stop,progress)
            if self.printer.position:self.events.put(('position',self.printer.position))
            return outcome+' | '+str(recorder.path)
        self.task('自动采样',work)

    def manual_capture(self):
        try:self.require(sensor=True);metadata=self.metadata('manual_point')
        except Exception as e:messagebox.showerror('尚不能采样',str(e));return
        def work():
            pos=self.fresh();self.printer.command('M400',timeout=75);pos=self.fresh();self.sensor.check()
            rec=Recorder(self.data,metadata);outcome='error'
            try:
                surface=self.calibration.height(pos['X'],pos['Y'])
                p={'point_id':1,**pos,'dx':pos['X']-self.calibration.cx,'dy':pos['Y']-self.calibration.cy,'depth':surface-pos['Z'],'surface_z':surface}
                frames,status=capture(self.sensor,self.stop,.5,1)
                rec.point(p,pos,frames,status);outcome=status
                if status!='valid':raise RuntimeError('当前点数据无效：'+status)
                return str(rec.path)
            finally:rec.close(outcome)
        self.task('记录当前点',work)

    def request_stop(self):
        self.stop.set()
        self.status.set('已请求停止：当前运动完成后中止采样并抬起；这是正常停止，不是硬件急停')

    def emergency(self):
        self.stop.set();self.armed.set(False)
        self.status.set('急停请求已发出：旧固件可能排队，请必要时立即切断电源。之后需重新校准。')
        if self.printer:
            def work():
                try:self.printer.emergency();self.log('已发送 M112；不能保证旧固件即时处理')
                except Exception as e:self.log('急停发送失败：'+str(e))
            threading.Thread(target=work,daemon=True).start()

    def disconnect(self):
        if self.busy:
            self.request_stop();return
        self.armed.set(False)
        def work():
            if self.sensor:self.sensor.close();self.sensor=None
            if self.printer:self.printer.close();self.printer=None
            self.events.put(('position',None))
        self.task('断开设备',work)

    def tick(self):
        for _ in range(200):
            try:kind,data=self.events.get_nowait()
            except queue.Empty:break
            if kind=='log':
                line=dt.datetime.now().strftime('%H:%M:%S')+' '+data+'\n'
                self.session_log.write(line);self.session_log.flush()
                self.log_box.configure(state='normal');self.log_box.insert('end',line)
                if int(self.log_box.index('end-1c').split('.')[0])>800:self.log_box.delete('1.0','200.0')
                self.log_box.see('end');self.log_box.configure(state='disabled')
            elif kind=='position':
                self.position=data
                if data and all(abs(data[k])<.001 for k in 'XYZ'):
                    self.armed.set(False)
                    self.pos_text.set('固件 XYZ=0 · 基准未确认 / 未验证归零')
                else:
                    self.pos_text.set('   '.join(f'{k} {data[k]:.3f}' for k in 'XYZ')+' mm' if data else 'X —     Y —     Z —')
            elif kind=='calibration_read':
                win,entries,pos=data
                if win.winfo_exists():
                    for key,axis in [('cx','X'),('cy','Y'),('surface','Z')]:entries[key].set(f'{pos[axis]:.3f}')
            elif kind in ('done','progress'):self.status.set(data)
            elif kind=='error':
                self.status.set('已停止：'+data);self.armed.set(False)
                messagebox.showerror('操作未完成',data)
            elif kind=='idle':self.busy=False
        if self.sensor:
            try:
                latest=self.sensor.check()
                self.sensor_text.set('   '.join(f'S{i+1}:{v:4}' for i,v in enumerate(latest[2][2:])))
            except Exception as e:self.sensor_text.set('九路数据：'+str(e))
        self.tick_id=self.root.after(100,self.tick)

    def close(self):
        if self.busy:
            self.request_stop();messagebox.showinfo('等待停止','请等待操作停止并抬起后再关闭窗口。');return
        if self.sensor:self.sensor.close()
        if self.printer:self.printer.close()
        self.root.after_cancel(self.tick_id)
        self.session_log.close();self.root.destroy()


if __name__=='__main__':
    root=tk.Tk();App(root);root.mainloop()
