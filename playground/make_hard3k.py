# -*- coding: utf-8 -*-
"""hard 감성 리뷰 3,000개 생성: 반전·부정어·반어법 각 1,000개(긍정 500·부정 500). 직접 쓴 100개 포함."""
import json, random, itertools, collections
rng = random.Random(2026)
hand = [json.loads(l) for l in open('/mnt/project-files/presentation/demo/hard_sentiment.jsonl', encoding='utf-8')]

S = ["스토리", "연기", "영상미", "음악", "연출", "캐스팅", "액션", "CG", "대사", "분위기", "색감", "OST", "주연 배우", "조연들", "카메라 워크", "소재", "세트장", "의상", "편집", "설정"]
POS_ADJ = ["좋고", "훌륭하고", "괜찮고", "멋지고", "완벽하고", "화려하고", "신선하고", "예쁘고", "대단하고", "인상적이고"]
POS_F = ["{a} {aa} {b}도 좋았", "{a}도 훌륭했", "{a}도 {b}도 완벽했", "{a} 하나는 최고였", "{a} 진짜 미쳤", "초반 {n}분은 정말 몰입했", "예고편은 소름 돋았", "기대 엄청 하고 갔", "평론가들이 극찬했", "원작은 명작이었", "1편은 인생 영화였", "배우 팬이라 기대했", "개봉 첫날 달려갔", "포스터부터 설렜", "감독 전작은 다 좋아했", "{a}{eun} 칭찬할 만했"]
NEG_F = ["초반엔 지루해서 끌까 했", "평점이 낮아서 기대 안 했", "{a}{i} 어설퍼서 걱정했", "포스터가 촌스러워서 망설였", "친구가 억지로 데려갔", "중간에 좀 늘어지긴 했", "유치할 줄 알았", "제목이 이상해서 망작인 줄 알았", "{a}{eun} 좀 아쉬웠", "러닝타임이 길어서 겁먹었", "주변에서 다 별로라고 했", "장르를 싫어해서 망설였", "{a}{i} 별로라는 평이 많았", "처음 {n}분은 졸았", "저예산 티가 났"]
CONN = ["는데", "지만", "는데 막상 보니", "는데 결론은", "지만 솔직히", "는데 끝까지 보니", "지만 결국"]
NEG_E = ["노잼", "지루함", "별로", "최악", "실망", "비추", "돈 아까움", "시간 낭비", "다시는 안 봄", "졸았다", "남는 게 없음", "결말이 엉망", "스토리가 산으로 감", "보다가 나옴", "망작", "추천 못 함", "기대 이하", "헛웃음만 나옴", "후회함", "내용이 텅 빔"]
POS_E = ["명작", "재밌음", "최고", "강추", "감동", "인생 영화", "대박", "몰입감 최고", "꼭 보세요", "순삭", "펑펑 울었다", "또 보고 싶다", "수작", "여운이 길다", "완전 만족", "웰메이드", "추천합니다", "시간 가는 줄 몰랐다", "기대 이상", "별점 다섯 개"]
TAIL = ["", "", "", " ㅠㅠ", " ㅋㅋ", "..", "!", " 진짜", " 솔직히", ".", " ㅡㅡ"]

def batchim(w):
    c = w[-1]
    return '가' <= c <= '힣' and (ord(c) - 0xAC00) % 28 != 0

def fill(t):
    a, b = rng.sample(S, 2)
    return t.format(a=a, b=b, aa=rng.choice(POS_ADJ), bb=rng.choice(POS_ADJ), n=rng.choice([10, 20, 30, 40]),
                    i="이" if batchim(a) else "가", eun="은" if batchim(a) else "는")

def flip(front, ends):
    f = fill(rng.choice(front))
    c = rng.choice(CONN)
    return f"{f}{c} {rng.choice(ends)}{rng.choice(TAIL)}"

# 부정어
SUBJ = ["스토리가", "연기가", "결말이", "두 시간이", "연출이", "전개가", "영화가", "러닝타임이", "음악이", "중반부가", "대사가", "캐릭터가"]
NEG_ADJ_STEM = ["지루하", "아깝", "실망스럽", "어색하", "뻔하", "유치하", "별로이", "산만하", "늘어지", "억지스럽"]
POS_ADJ_STEM = ["재밌", "좋", "감동적이", "자연스럽", "신선하", "괜찮", "흥미롭", "새롭", "몰입되", "인상적이"]
NOT_END = ["지 않았다", "지 않네", "지 않음", "지 않았어요", "진 않았다", "지는 않았다", "지 않더라", "지 않았음"]
DNEG_POS_EXTRA = ["추천 안 할 수가 없다", "안 보면 손해", "후회하지 않을 영화", "시간 아깝지 않았다", "실망할 틈이 없었다", "눈을 뗄 수가 없었다", "졸 틈이 없었다", "잊을 수 없는 영화", "울지 않을 수 없었다", "웃지 않을 수 없었다", "다시 안 볼 이유가 없다", "별점 안 줄 수가 없음", "못 만든 장면이 하나도 없음", "흠잡을 데가 없다", "아쉬운 점이 없진 않지만 안 볼 이유는 없다"]
DNEG_NEG_EXTRA = ["추천은 못 하겠다", "다시 보고 싶지는 않다", "두 번 볼 영화는 아님", "끝까지 집중이 안 됨", "이해가 안 되는 결말", "몰입이 하나도 안 됐다", "웃기지도 않고 슬프지도 않음", "기대만큼은 아니었다", "안 보는 걸 추천", "좋다고 할 수는 없음", "감동은 없지 않은데 남는 게 없다", "재미있다고 하기엔 무리", "볼 만하다고는 못 하겠음", "돈 내고 볼 영화는 아님", "기억에 남는 장면이 없다"]
PRE = ["", "", "솔직히 ", "생각보다 ", "의외로 ", "끝까지 보니 ", "확실히 ", "막상 보니 ", "개인적으로 ", "기대 안 했는데 "]
def dneg(label):
    if rng.random() < 0.35:
        return rng.choice(PRE) + rng.choice(DNEG_POS_EXTRA if label else DNEG_NEG_EXTRA) + rng.choice(TAIL)
    stem = rng.choice(NEG_ADJ_STEM if label else POS_ADJ_STEM)
    return f"{rng.choice(PRE)}{rng.choice(SUBJ)} {stem}{rng.choice(NOT_END)}{rng.choice(TAIL)}"

# 반어법
IRO_NEG = ["{t}이 {t10} 같았음", "돈 주고 {pain} 정말 행복했다^^", "잠 안 올 때 보면 최고의 수면제", "와 진짜 대단하다 이렇게 못 만들기도 힘든데", "감독님 덕분에 인내심이 늘었어요", "{snack}이 제일 재밌었음", "이 영화 덕분에 시계를 {k}번 봤다", "{a} 보고 감탄했다 어떻게 저렇게 못하지", "친구한테 꼭 추천할게 싫어하는 친구한테", "극장에서 다들 숙면하던데 효과 좋음", "역대급 {a} 역대급으로 엉망", "이 정도면 예술이다 지루함의 예술", "눈물 났다 {money} 아까워서", "대단한 반전이었다 재미가 없다는 반전", "보는 내내 행복했다 끝나길 기다리며", "{a} 담당자 상 줘야 함 최악상", "덕분에 {t} 동안 숙면했습니다 감사해요^^", "{money} 내고 벌 받는 기분 신선했다", "올해 본 영화 중 단연 최고의 시간 낭비", "엔딩 보고 박수 쳤다 드디어 끝나서", "이 영화 만든 사람들 존경함 용기가 대단해서", "{a} 정말 훌륭하네요 웃음 참느라 힘들었음", "인생에서 {t} 지우고 싶다 이 영화 덕분에", "역시 믿고 거르는 감독 이번에도 기대를 저버리지 않음", "감동 그 자체 {money} 날아간 감동"]
IRO_POS = ["이 영화 때문에 밤새 울었다 책임져라", "보지 마세요 인생 영화 될까 봐 무서움", "감독 미쳤다 이렇게 잘 만들면 반칙이지", "끝나고 일어날 수가 없었다 여운 때문에 최악이다 진짜", "이거 보고 다른 영화가 다 시시해짐 어떡함", "주말을 통째로 날렸다 {k}번 연속 봐서", "나쁜 영화 내 눈물 다 가져감", "너무 웃어서 배가 아프다 고소할 거임", "{snack} 하나도 못 먹음 너무 몰입해서", "잠을 못 잤다 계속 생각나서", "이 영화 본 걸 후회함 더 일찍 볼걸", "지갑이 털렸다 굿즈 사느라", "다음 편까지 어떻게 기다리냐 원망스럽다", "감독이 내 {t}을 훔쳐 갔다 아주 행복하게", "왜 이제 봤을까 나 자신 반성해", "{a} 때문에 화장 다 지워짐 물어내", "{k}번째 보는 중 이건 중독이다 병원 가야 할 듯", "옆 사람이 내 오열 소리에 놀람 민폐 영화", "이 영화 때문에 {a}에 빠져서 큰일 남", "{money}이 하나도 안 아까워서 억울함", "눈이 퉁퉁 부었다 감독 고소함", "이렇게 재밌으면 다른 영화들은 어쩌라는 거임", "엔딩크레딧까지 못 일어남 다리 저려서 원망함", "심장이 남아나질 않네 {a} 반칙임", "{t}이 {t10min} 같았다 너무 짧아"]
def iro(label):
    t = rng.choice(["두 시간", "2시간", "러닝타임", "세 시간", "한 시간 반"])
    return rng.choice(IRO_POS if label else IRO_NEG).format(
        t=t, t10=rng.choice(["20시간", "하루", "일주일", "영겁"]), t10min=rng.choice(["10분", "5분", "한순간"]),
        pain=rng.choice(["고생해서", "졸아서", "봐서", "벌 받아서"]), snack=rng.choice(["팝콘", "콜라", "나초", "광고", "예고편"]),
        k=rng.choice([3, 5, 10, 20]), a=rng.choice(S), money=rng.choice(["돈", "만 원", "티켓값", "VOD값"])) + rng.choice(["", "", "^^", " ㅎㅎ", " ㅋㅋ", "..", "!"])

rows, seen = [], set()
def add(t, typ, lab):
    t = " ".join(t.split())
    if t in seen: return False
    seen.add(t); rows.append({"text": t, "label": lab, "type": typ}); return True
for r in hand: add(r["text"], r["type"], r["label"])
cnt = collections.Counter((r["type"], r["label"]) for r in rows)
gens = {("반전", 0): lambda: flip(POS_F, NEG_E), ("반전", 1): lambda: flip(NEG_F, POS_E),
        ("부정어", 1): lambda: dneg(1), ("부정어", 0): lambda: dneg(0), ("반어법", 1): lambda: iro(1), ("반어법", 0): lambda: iro(0)}
for k, g in gens.items():
    tries = 0
    while cnt[k] < 500:
        tries += 1
        if add(g(), *k): cnt[k] += 1
        assert tries < 200000, k
rng.shuffle(rows)
print(len(rows), collections.Counter((r["type"], r["label"]) for r in rows))
with open('/mnt/project-files/presentation/demo/hard_sentiment.jsonl', 'w', encoding='utf-8') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
for k in gens:
    ex = [r["text"] for r in rows if (r["type"], r["label"]) == k][:5]
    print(k, ex)
