// 《雪霁初逢 · 神里绫华篇》剧本
// 步骤字段: sp(说话人) text 文本 | expr 表情 pose 姿势 cam 镜头 mood 场景氛围 fx 特效 favor 好感
// {choice:[{t,fav,goto}]} 选项 | {goto} 跳转 | {branch:{favorGte,goto,else}} 条件 | {end:{title,sub,kind}}
// 文本中 {name} 会替换为玩家名字

export const START = 'n_start';

export const STORY = {
  // ———— 序幕：神里屋敷 · 雪后初晴 ————
  n_start: [
    { mood: 'day', cam: 'full', pose: 'stand', expr: 'neutral' },
    { sp: '旁白', text: '稻妻城东，社奉行神里家。昨夜的雪下了整晚，直到清晨才停。' },
    { sp: '旁白', text: '庭院里，石灯笼覆着薄雪，白鹭池的水面映着初晴的天光。你受人之托，来给神里家送一封书信。' },
    { sp: '旁白', text: '侍卫通传之后，你被引入庭院——池畔立着一位身着蓝白装束的少女，正静静望着雪后的庭园。', cam: 'mid' },
    { sp: '绫华', text: '让您久等了。绫华代兄长向您问好——欢迎来到神里家，{name}。', expr: 'smile', pose: 'bow', cam: 'bust' },
    { sp: '我', text: '打扰了。这是委托我转交的书信，请过目。', pose: 'stand' },
    { sp: '绫华', text: '……嗯，确认无误。有劳您专程跑这一趟。', expr: 'serious', cam: 'face' },
    { sp: '绫华', text: '若不嫌弃，请容绫华尽一尽地主之谊。庭中新雪难得，陪我走一段，可好？', expr: 'smile', pose: 'tilt', cam: 'bust' },
    { choice: [
      { t: '「乐意之至。」', fav: 1, goto: 'n_r1a' },
      { t: '「和大小姐散步……会不会太失礼了？」', fav: 1, goto: 'n_r1b' },
      { t: '「其实，我早就想见识神里家的庭院了。」', fav: 2, goto: 'n_r1c' },
    ]},
  ],
  n_r1a: [
    { sp: '绫华', text: '呵呵，那么，请随我来。', expr: 'gentle', pose: 'stand' },
    { goto: 'n_walk' },
  ],
  n_r1b: [
    { sp: '绫华', text: '失礼？呵呵……在庭院里，没有社奉行，也没有大小姐，只有赏雪的两个人。', expr: 'gentle', pose: 'tilt', cam: 'face' },
    { goto: 'n_walk' },
  ],
  n_r1c: [
    { sp: '绫华', text: '哎呀，是吗？那今天，就让绫华为您做向导吧。', expr: 'happy', pose: 'tilt' },
    { sp: '绫华', text: '这座庭院的每一处景致，我可都如数家珍哦。', expr: 'wink', cam: 'face' },
    { goto: 'n_walk' },
  ],

  // ———— 第一幕：庭中漫步 ————
  n_walk: [
    { sp: '旁白', text: '你随她沿着回廊缓行。雪光潋滟，一只白鹭掠过池面，翅尖挑起细碎的银屑。', cam: 'side', pose: 'stand', expr: 'neutral' },
    { sp: '绫华', text: '这座庭院，是母亲在世时布置的。每逢初雪，我总会来这里走一走。', expr: 'gentle', cam: 'bust' },
    { sp: '绫华', text: '雪落无声，却能把喧嚣都盖住。在雪里，连心事都会变得安静。', expr: 'sad', cam: 'face' },
    { choice: [
      { t: '「那你的心事，愿意说给我听听吗？」', fav: 2, goto: 'n_r2a' },
      { t: '「确实，雪景让人心静。」', fav: 1, goto: 'n_r2b' },
      { t: '「站久了会着凉，还是回屋吧。」', fav: 0, goto: 'n_r2c' },
    ]},
  ],
  n_r2a: [
    { sp: '绫华', text: '诶……？', expr: 'surprised', cam: 'face' },
    { sp: '绫华', text: '……呵，您还真是，想到什么就说什么呢。', expr: 'shy', pose: 'lookAway' },
    { sp: '绫华', text: '不过——并不讨厌。等再熟悉一些，绫华或许真的会说给您听。', expr: 'smile', pose: 'stand' },
    { goto: 'n_invite' },
  ],
  n_r2b: [
    { sp: '绫华', text: '嗯。所以稻妻人常说：赏雪，其实是在赏心。', expr: 'smile' },
    { goto: 'n_invite' },
  ],
  n_r2c: [
    { sp: '绫华', text: '呵呵，谢谢您的体贴。不过剑术修行之人，没有那么怕冷哦？', expr: 'smile', pose: 'proud' },
    { goto: 'n_invite' },
  ],

  // ———— 邀约 ————
  n_invite: [
    { sp: '绫华', text: '对了。今夜城下町有花火大会——长野原花火店为庆贺雪停特意准备的。', expr: 'smile', cam: 'bust', pose: 'stand' },
    { sp: '绫华', text: '如果、如果您今晚没有别的安排……愿意陪绫华一起去看吗？', expr: 'shy', pose: 'shyDown', cam: 'face' },
    { choice: [
      { t: '「求之不得！」', fav: 2, goto: 'n_r3a' },
      { t: '「只要不耽误你的公务就好。」', fav: 1, goto: 'n_r3b' },
      { t: '「今晚恐怕不行……」', fav: -2, goto: 'n_r3c' },
    ]},
  ],
  n_r3a: [
    { sp: '绫华', text: '那么，一言为定。黄昏时分，鸣神大社的鸟居下见。', expr: 'happy', pose: 'tilt' },
    { sp: '绫华', text: '……请、请不要迟到哦？', expr: 'shy', cam: 'face' },
    { goto: 'n_festival' },
  ],
  n_r3b: [
    { sp: '绫华', text: '呵呵，今晚的公务，绫华早就提前做完了。', expr: 'wink', cam: 'face' },
    { sp: '绫华', text: '——从决定邀请您的那一刻起。', expr: 'shy', pose: 'lookAway' },
    { goto: 'n_festival' },
  ],
  n_r3c: [
    { sp: '绫华', text: '这样吗……也是，是绫华唐突了。', expr: 'sad', pose: 'shyDown', cam: 'face' },
    { sp: '绫华', text: '那……改日请您来神里家喝茶，可好？就当是送信的谢礼。', expr: 'smile', pose: 'stand' },
    { sp: '我', text: '（她笑得依旧得体，可你总觉得，方才有一瞬间，她眼里的光暗了下去。）' },
    { goto: 'n_tea' },
  ],

  // ———— 第二幕A：花火大会 ————
  n_festival: [
    { mood: 'festival', cam: 'full', pose: 'stand', expr: 'neutral' },
    { sp: '旁白', text: '入夜，城下町的长街挂满灯笼。烤团子的香气、捞金鱼的水声、孩童的笑闹，混着细细的雪沫在空气里浮动。' },
    { sp: '旁白', text: '她提着裙摆快步走来，呼出的白气在灯光里散开。', cam: 'mid' },
    { sp: '绫华', text: '久等了！……哇，人好多呀。这样热闹的街市，绫华还是第一次逛。', expr: 'happy', cam: 'bust' },
    { sp: '我', text: '第一次？' },
    { sp: '绫华', text: '嗯。以往每年，都只能在天守阁上远远看着城里的灯火。……今晚，是托您的福。', expr: 'gentle', cam: 'face' },
    { sp: '旁白', text: '走到捞金鱼的摊位前，她停下了脚步。水里一尾雪白的琉金，摇着尾巴游过她的目光。', cam: 'side' },
    { choice: [
      { t: '挽起袖子：「看我的。」（捞给她）', fav: 3, goto: 'n_r4a' },
      { t: '「想玩吗？我请客，你来试试。」', fav: 2, goto: 'n_r4b' },
      { t: '「金鱼有什么好看的，前面有烤鱿鱼。」', fav: -1, goto: 'n_r4c' },
    ]},
  ],
  n_r4a: [
    { sp: '旁白', text: '……你连破了三张纸网，摊主都有些看不下去了。第四次，纸网颤颤巍巍地兜住了那尾白金鱼。' },
    { sp: '绫华', text: '捞到了！{name}，捞到了！', expr: 'star', cam: 'face', pose: 'tilt' },
    { sp: '绫华', text: '……啊，失、失态了。咳。那么，这尾金鱼，绫华就却之不恭了。', expr: 'shy', pose: 'shyDown' },
    { sp: '绫华', text: '就叫它「雪见」吧。往后每次喂食，都会想起今晚呢。', expr: 'gentle', cam: 'bust', pose: 'stand' },
    { goto: 'n_fire' },
  ],
  n_r4b: [
    { sp: '旁白', text: '她接过纸网，屏息凝神——那认真的侧脸，像在道场里执剑对峙。' },
    { sp: '旁白', text: '手腕一沉一挑，一击即中。' },
    { sp: '绫华', text: '成功了！呵呵，「神里流·捞鱼术」，见笑了。', expr: 'happy', cam: 'face', pose: 'proud' },
    { goto: 'n_fire' },
  ],
  n_r4c: [
    { sp: '绫华', text: '……呵呵，您还真是坦率呢。', expr: 'annoyed', cam: 'face' },
    { sp: '绫华', text: '那就依您。不过烤鱿鱼的酱汁若是溅到衣服上，可要帮绫华想办法哦？', expr: 'smile' },
    { goto: 'n_fire' },
  ],

  // ———— 花火 ————
  n_fire: [
    { sp: '旁白', text: '忽然——「咚」的一声闷响，第一发花火冲上夜空。', fx: 'fireworks', cam: 'mid' },
    { sp: '绫华', text: '啊——', expr: 'surprised', cam: 'face', favor: 1 },
    { sp: '绫华', text: '……好美。原来在人群里、在街市中看花火，是这样的感觉。', expr: 'moved' },
    { sp: '绫华', text: '灯火、人声、还有身边的人。这些加在一起，才是花火真正的样子吧。', expr: 'gentle', cam: 'bust' },
    { sp: '绫华', text: '明年，后年……如果每年都能像这样看花火，该多好。', expr: 'shy', pose: 'lookAway', cam: 'face' },
    { sp: '我', text: '（雪片与火光一同落进她的眼睛里。你悄悄把这一幕，收进了记忆最深处。）' },
    { fx: 'fireworksStop' },
    { goto: 'n_night' },
  ],

  // ———— 第二幕B：茶会（拒绝邀约的分支） ————
  n_tea: [
    { mood: 'dusk', cam: 'full', pose: 'stand', expr: 'neutral' },
    { sp: '旁白', text: '数日后，你如约来到神里家。茶室里炭火轻响，窗外又开始落雪。' },
    { sp: '绫华', text: '您来了。请坐——今日的茶点，是托马新烤的栗羊羹。', expr: 'smile', cam: 'bust' },
    { sp: '旁白', text: '她跪坐在茶釜前，捧起茶筅。手腕起落，碧色的茶汤旋出细腻的沫花。', cam: 'side' },
    { sp: '绫华', text: '茶道讲究「一期一会」。此时此刻的相聚，一生只有一次，所以要以最郑重的心意相待。', expr: 'serious', cam: 'bust' },
    { choice: [
      { t: '认真地学着她的样子行礼、接茶', fav: 2, goto: 'n_r5a' },
      { t: '盯着她点茶的样子看出了神', fav: 1, goto: 'n_r5b' },
      { t: '手忙脚乱，差点打翻茶碗', fav: 0, goto: 'n_r5c' },
    ]},
  ],
  n_r5a: [
    { sp: '绫华', text: '……姿势很标准哦。看来您是用了心的。', expr: 'happy', cam: 'face' },
    { sp: '绫华', text: '以最郑重的心意，回应最郑重的心意——这样的人，绫华很愿意与之相交。', expr: 'gentle' },
    { goto: 'n_tea2' },
  ],
  n_r5b: [
    { sp: '绫华', text: '……那个，{name}？茶要凉了哦？', expr: 'shy', cam: 'face', pose: 'tilt' },
    { sp: '我', text: '啊……抱歉，只是觉得，点茶时候的你，整个人都在发光。' },
    { sp: '绫华', text: '发、发光……您这样说，绫华会不知道把手往哪里放的。', expr: 'shy2', pose: 'shyDown' },
    { goto: 'n_tea2' },
  ],
  n_r5c: [
    { sp: '旁白', text: '茶碗在你手里晃了半圈，茶汤险些泼出——千钧一发之际，她伸手扶住了碗沿。' },
    { sp: '绫华', text: '……噗。呵呵、呵呵呵……对不起，绫华不该笑的……呵呵呵。', expr: 'happy', cam: 'face' },
    { sp: '绫华', text: '没关系的。第一次都这样。——包括第一次忍笑失败的绫华。', expr: 'tehe' },
    { goto: 'n_tea2' },
  ],
  n_tea2: [
    { sp: '绫华', text: '和您在一起，时间总是过得很快。明明炭火才刚旺起来，天色却已经暗了。', expr: 'gentle', cam: 'bust', favor: 1 },
    { sp: '旁白', text: '茶过三巡，你起身告辞。她执意送你到庭院。' },
    { goto: 'n_night' },
  ],

  // ———— 第三幕：雪夜 · 白鹭池畔 ————
  n_night: [
    { mood: 'night', cam: 'full', pose: 'stand', expr: 'neutral' },
    { sp: '旁白', text: '夜深了，雪又落了下来。归途经过白鹭池畔时，她忽然停住了脚步。' },
    { sp: '绫华', text: '「白鹭公主」——大家都这么称呼我。举止得体、无可挑剔的，神里家的大小姐。', expr: 'serious', cam: 'side' },
    { sp: '绫华', text: '可那样的「绫华」，就像雪里的一株寒椿。谁都会驻足欣赏……却很少有人，真正走近。', expr: 'sad', cam: 'face' },
    { sp: '绫华', text: '今天的绫华，不是社奉行，也不是大小姐。只是一个看到花火会心跳、捞不到金鱼会懊恼的，普通的女孩子。', expr: 'gentle', cam: 'bust' },
    { sp: '绫华', text: '……这样的绫华，您觉得，还合格吗？', expr: 'shy', pose: 'tilt', cam: 'face' },
    { choice: [
      { t: '「在我眼里，你一直都只是绫华。我想留在你身边，看每一年的初雪。」', fav: 0, goto: 'n_confess' },
      { t: '「当然合格。我们永远是最好的朋友。」', fav: 0, goto: 'n_friend' },
      { t: '（沉默地看着她）', fav: 0, goto: 'n_miss' },
    ]},
  ],
  n_confess: [
    { branch: { favorGte: 8, goto: 'n_true', else: 'n_almost' } },
  ],

  // ———— TRUE END：雪中之舞 ————
  n_true: [
    { sp: '绫华', text: '……！', expr: 'surprised', cam: 'face' },
    { sp: '旁白', text: '雪落在她的睫毛上。她垂下眼，又抬起来——那双眼睛里的光，比今晚所有的花火都亮。' },
    { sp: '绫华', text: '其实……那封送到神里家的书信，是绫华拜托兄长安排的。', expr: 'shy', pose: 'lookAway' },
    { sp: '绫华', text: '否则，怎么会有理由，认识早就想认识的人呢？', expr: 'shy2', pose: 'shyDown', cam: 'face' },
    { sp: '我', text: '（原来如此——从一开始，这场初逢就是她鼓起的全部勇气。）' },
    { sp: '绫华', text: '雪霁天晴之时，梅花会开。绫华的心意，也一样。', expr: 'gentle', cam: 'bust', pose: 'stand' },
    { sp: '绫华', text: '那么——作为回应，请与我共舞一曲，可好？就在这雪里。', expr: 'happy', cam: 'mid' },
    { fx: 'dance' },
    { sp: '旁白', text: '雪光为灯，天地为台。白鹭公主向你伸出手——这一支舞，只为你一人而舞。', cam: 'orbit' },
    { sp: '绫华', text: '此情此景，此生不忘。……往后的每一场初雪，都请多指教了，{name}。', expr: 'gentle' },
    { end: { title: '雪中之舞', sub: '❄ TRUE END ❄', kind: 'true' } },
  ],

  // ———— NORMAL END：未积之雪 ————
  n_almost: [
    { sp: '绫华', text: '……谢谢您。能听到这句话，绫华很高兴。真的。', expr: 'moved', cam: 'face' },
    { sp: '绫华', text: '只是……心意这种东西，像庭院里的雪，要一层一层落下来，才积得厚实。', expr: 'gentle', pose: 'lookAway' },
    { sp: '绫华', text: '所以——请再多来神里家几次吧。下一场初雪时，绫华想再听您说一遍今天的话。', expr: 'smile', pose: 'tilt', cam: 'bust' },
    { sp: '旁白', text: '她合拢双手，向你郑重一礼。雪还在落，来日方长。' },
    { end: { title: '未积之雪', sub: '❄ NORMAL END ❄ —— 好感再高一些，结局会不一样', kind: 'normal' } },
  ],

  // ———— FRIEND END ————
  n_friend: [
    { sp: '绫华', text: '……嗯，朋友。', expr: 'smile', cam: 'face' },
    { sp: '绫华', text: '有您这样的朋友，是绫华的幸运。今后，也请多多关照了。', expr: 'gentle', pose: 'bow' },
    { sp: '旁白', text: '她笑得一如既往地完美。只是转身时，你似乎听见一声极轻的、落进雪里的叹息。', cam: 'side' },
    { end: { title: '挚友之约', sub: '❄ FRIEND END ❄ —— 也许，还有别的可能', kind: 'friend' } },
  ],

  // ———— MISS END ————
  n_miss: [
    { sp: '旁白', text: '你张了张口，却什么也没有说出来。雪，无声地落着。', cam: 'side' },
    { sp: '绫华', text: '……夜深了。今天，谢谢您陪绫华走了这么远。', expr: 'sad', cam: 'face' },
    { sp: '绫华', text: '请回吧，路上小心。……再会。', expr: 'smile', pose: 'bow' },
    { sp: '旁白', text: '白色的身影消失在门内。你忽然明白：有些话如果不说，就会像雪一样——天亮之前，就化了。', cam: 'full' },
    { end: { title: '雪融无声', sub: '❄ MISS END ❄ —— 在最后，勇敢一点', kind: 'miss' } },
  ],
};

// —— 自由互动模式的台词池 ——
export const FREE_TALK = {
  chat: [
    { text: '神里流剑术讲究「心如明镜」。……不过在您面前，这面镜子偶尔会起雾呢。', expr: 'shy', pose: 'lookAway' },
    { text: '下次泡茶给您喝吧。托马教了我新的点心配方，正想找人试试味道……诶，不、不是拿您做实验的意思！', expr: 'shy2', pose: 'tilt' },
    { text: '兄长常年忙于政务。若是让他知道绫华在这里偷闲……大概，会想跟我换班吧。呵呵。', expr: 'gentle', pose: 'stand' },
    { text: '社奉行的公务确实繁重。但正因如此，像这样的闲暇才格外珍贵。', expr: 'smile', pose: 'stand' },
    { text: '大家都说雪是冷的。可绫华总觉得——雪落下来，是为了让人与人靠得更近一些。', expr: 'gentle', pose: 'tilt' },
    { text: '白鹭是很骄傲的鸟哦。不过它们只是看起来清冷……其实，也会期待有人陪伴。', expr: 'smile', pose: 'tilt' },
    { text: '想看绫华练剑吗？那，请站远一些——剑锋无眼，而绫华舍不得。', expr: 'wink', pose: 'proud' },
    { text: '听说璃月的夜市比稻妻还要热闹……有机会的话，想和您一起去看看。', expr: 'star', pose: 'stand' },
    { text: '今晚的月色很好。……不，绫华没有别的意思。……大概，没有。', expr: 'shy', pose: 'lookAway' },
    { text: '「雪霁梅香」——雪停之后，梅花的香气才会漫开。有些美好，值得等待。', expr: 'serious', pose: 'stand' },
  ],
  praise: [
    { text: '诶？突、突然说这种话……绫华的修行还不到家，脸红是藏不住的。', expr: 'shy2', pose: 'shyDown' },
    { text: '呵呵，谢谢夸奖。不过再说下去，绫华今晚就要睡不着了哦？', expr: 'wink', pose: 'tilt' },
    { text: '……唔。作为回礼：您认真起来的样子，也很好看。……说、说完了！', expr: 'tehe', pose: 'lookAway' },
    { text: '真是的……您这样毫无防备地夸人，对心脏不太好。——绫华的心脏。', expr: 'annoyed', pose: 'tilt' },
  ],
  patFirst: { text: '诶……？！', expr: 'surprised', pose: 'stand' },
  pat: [
    { text: '头、头发会乱掉的……不过，再一会儿也、也没关系。', expr: 'shy', pose: 'shyDown' },
    { text: '……很温暖。像晒过太阳的雪。', expr: 'gentle', pose: 'tilt' },
    { text: '唔……在神里家，可没有人敢这样摸大小姐的头。您是第一个。', expr: 'shy2', pose: 'tilt' },
  ],
  patMany: [
    { text: '再、再这样下去，绫华可要收「摸头税」了哦？', expr: 'annoyed', pose: 'tilt' },
    { text: '……好啦，够了够了。再摸，发饰真的要歪了。', expr: 'tehe', pose: 'lookAway' },
  ],
  dance: { text: '那么——献丑了。神里流·雪见之舞。……请您，不要移开视线哦。', expr: 'gentle', pose: 'stand' },
};
