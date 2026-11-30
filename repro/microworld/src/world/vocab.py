# 生成の段: 記号表と語彙。生成と検査の段だけで使う。
from __future__ import annotations

PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"
SPECIAL = [PAD, BOS, EOS]
FUNCTION = ["。", "、", "が", "を", "は", "と", "の", "か", "です", "では", "ありません",
            "どちら", "どれ", "だけ", "のみ", "その"]
VERBS = ["食べました", "食べた", "買いました", "買った", "来ました", "来た"]
ANSWERS = ["はい", "いいえ", "わかりません", "どちらとも読めます"]
AXES = ["大きさ", "色", "速さ", "価格", "気性", "味", "年齢", "温度"]

PERSON_J = ["田中", "鈴木", "佐藤", "高橋", "小林", "加藤", "山本"]
PERSON_P = ["吉田", "山口", "松本", "木村"]
PERSON_VAR = {"田中": "たなか", "鈴木": "すずき"}
ANIMAL_J = ["ポチ", "タマ", "クロ", "ミケ", "コロ", "マル", "レオ"]
ANIMAL_P = ["シロ", "ハナ", "チビ"]
ANIMAL_VAR = {"ポチ": "ぽち", "タマ": "たま"}
FOOD_J = ["ラーメン", "カレー", "パン", "りんご", "ピザ", "ケーキ"]
FOOD_P = ["うどん", "すし", "みかん", "もち"]
FOOD_VAR = {"ラーメン": "らーめん", "カレー": "かれー"}
PROP_J = ["大型", "小型", "白", "黒", "茶", "俊足", "鈍足", "高価", "安価", "温厚", "活発", "臆病", "甘口", "辛口"]
PROP_P = ["年長", "年少", "高温", "低温"]

VARIANT = {**PERSON_VAR, **ANIMAL_VAR, **FOOD_VAR}
VARIANT_BACK = {v: k for k, v in VARIANT.items()}

CONTENT = (PERSON_J + PERSON_P + list(PERSON_VAR.values()) + ANIMAL_J + ANIMAL_P + list(ANIMAL_VAR.values())
           + FOOD_J + FOOD_P + list(FOOD_VAR.values()) + PROP_J + PROP_P)

SYMBOLS = SPECIAL + FUNCTION + VERBS + ANSWERS + AXES + CONTENT
N_SYM = 92
assert len(SYMBOLS) == N_SYM and len(set(SYMBOLS)) == N_SYM, len(SYMBOLS)
ID = {s: i for i, s in enumerate(SYMBOLS)}

AXIS_MEMBERS = {
    "大きさ": ["大型", "小型"], "色": ["白", "黒", "茶"], "速さ": ["俊足", "鈍足"],
    "価格": ["高価", "安価"], "気性": ["温厚", "活発", "臆病"], "味": ["甘口", "辛口"],
    "年齢": ["年長", "年少"], "温度": ["高温", "低温"],
}
PLAIN_AXES = {"年齢", "温度"}
JUDGMENT_AXES = {"person": ["速さ"], "animal": ["大きさ", "色", "速さ", "気性"], "food": ["大きさ", "価格", "味"]}
# 主語の種類と軸の対応 (第 2.2 節の表)
SORT_AXES = {
    "person": ["速さ", "年齢"],
    "animal": ["大きさ", "色", "速さ", "気性", "年齢"],
    "food": ["大きさ", "価格", "味", "温度"],
}

# K11 の類 (評価側だけが持つ)
def symbol_class(s: str) -> str | None:
    base = VARIANT_BACK.get(s, s)
    if base in PERSON_J or base in PERSON_P:
        return "人物"
    if base in ANIMAL_J or base in ANIMAL_P:
        return "動物"
    if base in FOOD_J or base in FOOD_P:
        return "食べ物"
    if base in PROP_J or base in PROP_P:
        return "性質"
    if base in AXES:
        return "軸名"
    return None

PLAIN_CONTENT = set(PERSON_P + ANIMAL_P + FOOD_P + PROP_P)
PLAIN_AXIS = {"年齢", "温度"}
JUDGMENT_CONTENT = set(PERSON_J + ANIMAL_J + FOOD_J + PROP_J) | set(VARIANT.values())


def canonical(s: str) -> str:
    return VARIANT_BACK.get(s, s)


def encode(tokens: list[str]) -> list[int]:
    return [ID[t] for t in tokens]


def kind_of_noun(s: str) -> str | None:
    c = symbol_class(s)
    return {"人物": "person", "動物": "animal", "食べ物": "food"}.get(c)
