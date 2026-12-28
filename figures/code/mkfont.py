"""Turn Inter (OpenType/CFF) into TrueType outlines so that PDF figures embed Type 42 fonts. The result is in the folder fonts. argument: folder with the files Inter-*.otf"""
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools import subset
import os, sys
S = os.path.join(sys.argv[1], '')
for w in ('Regular', 'Medium', 'SemiBold', 'Bold', 'Italic', 'MediumItalic', 'SemiBoldItalic'):
    f = TTFont(S + f'Inter-{w}.otf'); o = subset.Options(); o.layout_features = ['kern']; o.name_IDs = ['*']; o.notdef_outline = True
    u = list(range(0x20, 0x17f)) + list(range(0x370, 0x400)) + [0x2010, 0x2011, 0x2012, 0x2013, 0x2018, 0x2019, 0x201c, 0x201d, 0x2022, 0x2026, 0x2032, 0x2190, 0x2191, 0x2192, 0x2193, 0x2194, 0x2208, 0x2211, 0x221a, 0x221e, 0x2212, 0x2248, 0x2260, 0x2264, 0x2265, 0x22c5, 0x2016] + list(range(0x2070, 0x209d)) + [0x0302, 0x0303]
    s = subset.Subsetter(o); s.populate(unicodes=u); s.subset(f); gs = f.getGlyphSet(); order = f.getGlyphOrder(); g = {}
    for n in order: p = TTGlyphPen(gs); gs[n].draw(Cu2QuPen(p, 1.0, reverse_direction=True)); g[n] = p.glyph()
    f['loca'] = newTable('loca'); t = f['glyf'] = newTable('glyf'); t.glyphOrder = order; t.glyphs = g; f['hmtx'].metrics = {n: (f['hmtx'][n][0], g[n].xMin if hasattr(g[n], 'xMin') and g[n].numberOfContours else 0) for n in order}
    m = f['maxp']; m.tableVersion = 0x00010000
    for k, v in dict(maxZones=1, maxTwilightPoints=0, maxStorage=0, maxFunctionDefs=0, maxInstructionDefs=0, maxStackElements=0, maxSizeOfInstructions=0, maxComponentElements=0, maxPoints=0, maxContours=0, maxCompositePoints=0, maxCompositeContours=0, maxComponentDepth=0).items(): setattr(m, k, v)
    p = f['post']; p.formatType = 2.0; p.extraNames = []; p.mapping = {}; p.glyphOrder = order; del f['CFF ']; f.sfntVersion = '\000\001\000\000'
    for r in f['name'].names:
        fam = {'Medium': 'InterFigM', 'MediumItalic': 'InterFigM', 'SemiBold': 'InterFigS', 'SemiBoldItalic': 'InterFigS'}.get(w, 'InterFig')
        if r.nameID in (1, 16): r.string = fam
        if r.nameID in (2, 17): r.string = 'Bold' if w == 'Bold' else 'Italic' if 'Italic' in w else 'Regular'
        if r.nameID == 4: r.string = fam + (' Bold' if w == 'Bold' else ' Italic' if 'Italic' in w else '')
        if r.nameID == 6: r.string = 'InterFig-' + w
    f['OS/2'].usWeightClass = 700 if w == 'Bold' else 400
    f.save(f'fonts/InterFig-{w}.ttf')
print(sorted(os.listdir('fonts')))
