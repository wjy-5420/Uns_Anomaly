"""Show all bidirectionally consistent automatic end_cap candidates for review."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

from fiveview.output import write_json
from fiveview.roi import product_input
from fiveview.types import VIEWS


def run(args):
    records=[]
    for code in args.inputs:
        graph=json.loads(code.read_text())
        for product in graph['products']:
            if 'edges' in product:
                for edge in product['edges']:
                    records.extend((product['source_id'],edge['anchor'],edge['target'],candidate)
                                   for candidate in edge['candidates'] if candidate['numeric_pass'])
            else:
                records.extend((product['provenance']['source_id'],'C2','C4',candidate)
                               for candidate in product['candidates'] if candidate['numeric_pass'])
    args.output.mkdir(parents=True,exist_ok=True)
    summary=[]
    for i,(case,anchor,target,c) in enumerate(records,1):
        product,images=product_input(args.data,case)
        photo=Image.new('RGB',(672,358),'white')
        draw=ImageDraw.Draw(photo)
        for col,(view,xy) in enumerate(((anchor,c['source_xy']),(target,c['target_sift_xy']))):
            x,y=map(round,xy)
            im=Image.fromarray(images[VIEWS.index(view)]).crop((x-70,y-70,x+70,y+70))
            display=ImageEnhance.Brightness(im).enhance(2.).resize((320,320))
            photo.paste(display,(336*col+8,29))
            cx,cy=336*col+168,189
            draw.line((cx-10,cy,cx+10,cy),fill='yellow',width=2)
            draw.line((cx,cy-10,cx,cy+10),fill='yellow',width=2)
            draw.text((336*col+8,7),f'{product.serial} {view} {x}, {y} | contrast enhanced',fill='black')
        name=f'candidate-{i:03d}.jpg'
        photo.save(args.output/name,quality=94)
        summary.append({'source_id':case,'pair':[anchor,target],'image':name,**c,
                        'manual_surface_review':'pending'})
    write_json(args.output/'manifest.json',{'numeric_candidates':summary})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('data','output'):
        cli.add_argument(f'--{name}',type=Path,required=True)
    cli.add_argument('inputs',type=Path,nargs='+')
    run(cli.parse_args())
