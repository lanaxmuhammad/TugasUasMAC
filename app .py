import pandas as pd
import streamlit as st
from sklearn.tree import DecisionTreeClassifier

# kode huruf dataset -> arti
ARTI = {
 "cap-shape": "b=lonceng c=kerucut x=cembung f=datar k=berbonggol s=cekung",
 "cap-surface": "f=berserat g=beralur y=bersisik s=halus",
 "cap-color": "n=cokelat b=krem-tua c=kayu-manis g=abu-abu r=hijau p=merah-muda u=ungu e=merah w=putih y=kuning",
 "bruises": "t=ada f=tidak-ada",
 "odor": "a=almond l=adas c=kreosot y=amis f=busuk m=apak n=tidak-berbau p=menyengat s=pedas",
 "gill-attachment": "a=menempel d=menurun f=bebas n=bertakik",
 "gill-spacing": "c=rapat w=padat d=jarang",
 "gill-size": "b=lebar n=sempit",
 "gill-color": "k=hitam n=cokelat b=krem-tua h=cokelat-tua g=abu-abu r=hijau o=oranye p=merah-muda u=ungu e=merah w=putih y=kuning",
 "stalk-shape": "e=membesar t=meruncing",
 "stalk-root": "b=bulat c=gada u=mangkuk e=rata z=rizomorf r=berakar ?=tidak-diketahui",
 "veil-type": "p=sebagian u=menyeluruh",
 "veil-color": "n=cokelat o=oranye w=putih y=kuning",
 "ring-number": "n=nol o=satu t=dua",
 "ring-type": "c=jaring e=cepat-hilang f=melebar l=besar n=tidak-ada p=menggantung s=berselubung z=zona",
 "spore-print-color": "k=hitam n=cokelat b=krem-tua h=cokelat-tua r=hijau o=oranye u=ungu w=putih y=kuning",
 "population": "a=melimpah c=bergerombol n=banyak s=tersebar v=beberapa y=sendiri",
 "habitat": "g=rumput l=daun m=padang p=jalur u=kota w=limbah d=hutan",
}
SURFACE = "f=berserat y=bersisik k=seperti-sutra s=halus"
COLOR = "n=cokelat b=krem-tua c=kayu-manis g=abu-abu o=oranye p=merah-muda e=merah w=putih y=kuning"
for posisi in ("above", "below"):
    ARTI[f"stalk-surface-{posisi}-ring"] = SURFACE
    ARTI[f"stalk-color-{posisi}-ring"] = COLOR

@st.cache_resource
def latih():
    df = pd.read_csv("mushrooms.csv").rename(columns={"type": "class"})
    df.columns = df.columns.str.replace("_", "-")
    X = df.drop(columns="class")
    model = DecisionTreeClassifier(random_state=42)
    model.fit(pd.get_dummies(X), df["class"])
    return X, model

st.title("Klasifikasi Jamur Beracun dan Aman")
st.warning("Untuk tugas kuliah saja. Jangan dipakai untuk menentukan jamur liar boleh dimakan.")
X, model = latih()
pilihan = {}
kolom = st.columns(2)
for i, nama in enumerate(X.columns):
    arti = dict(p.split("=") for p in ARTI.get(nama, "").split())
    pilihan[nama] = kolom[i % 2].selectbox(
        nama, sorted(X[nama].unique()),
        format_func=lambda v, a=arti: a.get(v, v))

if st.button("Prediksi", type="primary"):
    data = pd.get_dummies(pd.DataFrame([pilihan])).reindex(columns=model.feature_names_in_, fill_value=0)
    if model.predict(data)[0] == "p":
        st.error("Hasil model: BERACUN")
    else:
        st.success("Hasil model: aman (menurut data latih)")
