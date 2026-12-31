"""Both ranks execute the same official request. Timing begins at the ready barrier."""
from fast import *
from dual_load import DistributedLoader
from inference.infra import parallel

@t.no_grad()
def execute():
    if parallel.is_main():
        check_files('aux.json',{'text_encoder','base','turbo_vae','ear_vae'})
        check_files('nvfp4.json',{'nvfp4'})
    t.manual_seed(42)
    req=request()
    flags=os.environ['FEATURES'].split(',')
    emit('request',torch=t.__version__,cuda=t.version.cuda,utc=stamp(),features=flags,**dataclasses.asdict(req))
    configure([x for x in flags if x!='stage'])
    loader=DistributedLoader(stop=40)
    gen.load_layer=loader
    try:
        runner=StreamedPipeline()
        loader.install_order(runner.model)
        empty()
        parallel.barrier()
        t.cuda.synchronize()
        emit('ready',utc=stamp())
        start=time.perf_counter()
        result=runner.generate(req)
        if parallel.is_main():
            gen.save_result(runner,req,*result,start)
        else:
            assert result is None
            emit('sampled',layers=runner.layers)
        assert runner.layers==640 and not runner.active
    finally:
        loader.close()
