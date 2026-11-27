import requests,time,sys,os,json
coin,bar,budget=sys.argv[1],sys.argv[2],float(sys.argv[3])
mt=0 if bar=='1H' else int(time.time()*1000)-2*365*86400*1000
fn=f'raw_{coin}_{bar}.jsonl'
after=None
if os.path.exists(fn):
    last=open(fn).read().strip().split('\n')[-1]
    after=json.loads(last)[0] if last else None
t0=time.time();f=open(fn,'a');n=0
while time.time()-t0<budget:
    p={'instId':f'{coin}-USDT-SWAP','bar':bar,'limit':100}
    if after:p['after']=after
    try:d=requests.get('https://www.okx.com/api/v5/market/history-candles',params=p,timeout=15).json().get('data',[])
    except Exception:time.sleep(1);continue
    if not d:print('END');break
    for r in d:f.write(json.dumps(r)+'\n')
    f.flush();after=d[-1][0];n+=len(d)
    if int(after)<mt:print('END');break
    time.sleep(0.1)
print(coin,bar,n,time.strftime('%Y-%m-%d',time.gmtime(int(after)/1000)))
