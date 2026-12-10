
from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
import matplotlib.pyplot as plt
import numpy as np
from tkinter.filedialog import askopenfilename
import os
import json
import cv2
from sklearn.model_selection import train_test_split, learning_curve, StratifiedKFold, GridSearchCV
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, f1_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import imutils
from tensorflow.keras.utils import to_categorical
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten, Input, RandomFlip, RandomRotation, RandomZoom
from keras.layers import Convolution2D
from keras.models import Sequential, Model
from keras.models import model_from_json
from keras.applications import ResNet50, MobileNetV2
from keras.applications.efficientnet import EfficientNetB0
import pickle
from sklearn import metrics
import ftplib
from sklearn import svm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tkinter import ttk
import threading
from concurrent.futures import ThreadPoolExecutor
import urllib.request
import urllib.error

main = tkinter.Tk()
main.title("Identifying Bone Tumor using Radiographs") #designing main screen
main.geometry("1300x1200")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'Model')
KNOWLEDGE_PATH = os.path.join(BASE_DIR, 'bone_tumor_knowledge.txt')

filename = ''
accuracy = 0
comparison_results = {}
X = []
Y = []
classifier = None
class_labels = []
graph_executor = ThreadPoolExecutor(max_workers=4)
GRAPH_DIR = os.path.join(BASE_DIR, 'results', 'graphs')

MODEL_SPECS = {
    'CNN': ('model.json', 'model_weights.h5', (128, 128, 1)),
    'ResNet50': ('resnet50.json', 'resnet50_weights.h5', (128, 128, 3)),
    'EfficientNet': ('efficientnet.json', 'efficientnet_weights.h5', (128, 128, 3)),
    'MobileNetV2': ('mobilenetv2.json', 'mobilenetv2_weights.h5', (128, 128, 3)),
}
COMPARISON_MODELS = ('CNN', 'SVM', 'ResNet50', 'EfficientNet', 'MobileNetV2')

def model_path(filename):
    return os.path.join(MODEL_DIR, filename)


def training_history_path(model_name):
    return model_path(f'{model_name.lower()}_history.pckl')


def save_training_history(model_name, history):
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(training_history_path(model_name), 'wb') as history_file:
        pickle.dump(history, history_file)


def save_evaluation(model_name, y_true, probabilities, y_pred, class_names):
    os.makedirs(MODEL_DIR, exist_ok=True)
    np.savez_compressed(
        model_path(f'{model_name.lower()}_evaluation.npz'),
        y_true=np.asarray(y_true), probabilities=np.asarray(probabilities),
        y_pred=np.asarray(y_pred), class_names=np.asarray(class_names),
        dataset_signature=np.asarray(dataset_signature()),
        model_signature=np.asarray(model_signature(model_name)),
    )


def dataset_signature():
    import hashlib
    digest = hashlib.sha256()
    digest.update(np.asarray(Y).tobytes())
    digest.update(str(np.asarray(X).shape).encode('utf-8'))
    digest.update(np.asarray(X).tobytes())
    return digest.hexdigest()


def model_signature(model_name):
    import hashlib
    digest = hashlib.sha256()
    if model_name == 'SVM':
        digest.update(b'HOG+StandardScaler+GridSearchCV(SVC class_weight=balanced)')
        return digest.hexdigest()
    for name in [MODEL_SPECS[model_name][1]]:
        path = model_path(name)
        if os.path.exists(path):
            with open(path, 'rb') as model_file:
                for block in iter(lambda: model_file.read(1024 * 1024), b''):
                    digest.update(block)
    return digest.hexdigest()


def load_model_for_evaluation(model_name):
    json_name, weights_name, _ = MODEL_SPECS[model_name]
    with open(model_path(json_name), 'r', encoding='utf-8') as model_file:
        model = model_from_json(model_file.read())
    model.load_weights(model_path(weights_name))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def shared_test_indices(labels):
    indices = np.arange(len(labels))
    _, test_indices = train_test_split(
        indices, test_size=0.2, random_state=0, stratify=labels
    )
    return test_indices


def shared_train_validation_indices(labels, test_indices):
    all_train = np.setdiff1d(np.arange(len(labels)), test_indices)
    train_indices, validation_indices = train_test_split(
        all_train, test_size=0.2, random_state=1, stratify=np.asarray(labels)[all_train]
    )
    return train_indices, validation_indices


def prepare_model_inputs(model_name, image_array):
    """Apply the matching input scale expected by each saved model family."""
    images = np.asarray(image_array).astype('float32')
    if model_name == 'CNN':
        return images
    images = prepare_rgb_images(images)
    if model_name == 'ResNet50':
        from tensorflow.keras.applications.resnet50 import preprocess_input
        return preprocess_input(images.copy())
    if model_name == 'MobileNetV2':
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        return preprocess_input(images.copy())
    # EfficientNetB0 includes its own rescaling layer and expects 0..255 input.
    return images


def extract_svm_features(image_array):
    hog = cv2.HOGDescriptor((128, 128), (16, 16), (8, 8), (8, 8), 9)
    return np.asarray([hog.compute(np.asarray(image).reshape(128, 128).astype('uint8')).ravel()
                       for image in image_array], dtype='float32')


def fit_svm_classifier(features, labels):
    estimator = make_pipeline(
        StandardScaler(),
        svm.SVC(probability=True, class_weight='balanced', random_state=0)
    )
    folds = min(4, int(np.bincount(np.asarray(labels, dtype=int)).min()))
    if folds < 2:
        estimator.fit(features, labels)
        return estimator
    search = GridSearchCV(
        estimator,
        {'svc__C': [0.1, 1, 10, 100], 'svc__gamma': ['scale', 0.001, 0.01]},
        scoring='accuracy', cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=2),
        n_jobs=1, refit=True,
    )
    search.fit(features, labels)
    return search.best_estimator_


def evaluate_saved_models():
    """Evaluate saved classifiers on one deterministic holdout of loaded dataset."""
    if len(X) == 0 or len(Y) == 0 or len(X) != len(Y):
        raise ValueError('Upload the dataset and run Dataset Preprocessing first.')
    labels = np.asarray(Y)
    test_indices = shared_test_indices(labels)
    train_indices = np.setdiff1d(np.arange(len(labels)), test_indices)
    class_names = load_saved_class_labels() or [str(i) for i in sorted(np.unique(labels))]
    saved = {}
    svm_features = extract_svm_features(X)
    svm_path = model_path('svm_evaluation.npz')
    if os.path.exists(svm_path):
        try:
            with np.load(svm_path, allow_pickle=False) as stored:
                if (np.array_equal(stored['y_true'], labels[test_indices]) and
                        np.array_equal(stored['class_names'], np.asarray(class_names)) and
                        stored['dataset_signature'].item() == dataset_signature() and
                        stored['model_signature'].item() == model_signature('SVM')):
                    saved['SVM'] = {key: stored[key] for key in stored.files}
        except (OSError, ValueError, KeyError):
            pass
    if 'SVM' not in saved:
        model = fit_svm_classifier(svm_features[train_indices], labels[train_indices])
        probabilities = model.predict_proba(svm_features[test_indices])
        predictions = model.classes_[np.argmax(probabilities, axis=1)]
        save_evaluation('SVM', labels[test_indices], probabilities, predictions, class_names)
        with np.load(svm_path, allow_pickle=False) as stored:
            saved['SVM'] = {key: stored[key] for key in stored.files}

    for model_name, (_, _, input_shape) in MODEL_SPECS.items():
        evaluation_path = model_path(f'{model_name.lower()}_evaluation.npz')
        if os.path.exists(evaluation_path):
            try:
                with np.load(evaluation_path, allow_pickle=False) as stored:
                    if (np.array_equal(stored['y_true'], labels[test_indices]) and
                            np.array_equal(stored['class_names'], np.asarray(class_names)) and
                            stored['dataset_signature'].item() == dataset_signature() and
                            stored['model_signature'].item() == model_signature(model_name)):
                        saved[model_name] = {key: stored[key] for key in stored.files}
                        continue
            except (OSError, ValueError, KeyError):
                pass
        if not (os.path.exists(model_path(MODEL_SPECS[model_name][0])) and
                os.path.exists(model_path(MODEL_SPECS[model_name][1]))):
            continue
        model = load_model_for_evaluation(model_name)
        model_X = prepare_model_inputs(model_name, X)
        probabilities = model.predict(model_X[test_indices], verbose=0)
        predictions = np.argmax(probabilities, axis=1)
        save_evaluation(model_name, labels[test_indices], probabilities, predictions, class_names)
        with np.load(evaluation_path, allow_pickle=False) as stored:
            saved[model_name] = {key: stored[key] for key in stored.files}
    return saved


def load_saved_preprocessed_dataset():
    global X, Y, class_labels
    data_path = model_path('myimg_data.txt.npy')
    labels_path = model_path('myimg_label.txt.npy')
    if not (os.path.exists(data_path) and os.path.exists(labels_path)):
        raise FileNotFoundError('Preprocessed dataset is missing. Upload and preprocess the dataset first.')
    X = np.load(data_path)
    Y = np.load(labels_path)
    class_labels = load_saved_class_labels()


def evaluate_models_for_graphs():
    """Run saved models against the same held-out images and persist predictions."""
    try:
        if len(X) == 0 or len(Y) == 0:
            load_saved_preprocessed_dataset()
        evaluate_saved_models()
    except Exception as error:
        messagebox.showwarning('Model Evaluation Unavailable', str(error))

def load_saved_class_labels():
    global class_labels
    labels_path = model_path('class_labels.json')
    if os.path.exists(labels_path):
        try:
            with open(labels_path, 'r') as labels_file:
                class_labels = json.load(labels_file)
        except Exception:
            class_labels = []
    return class_labels


def save_class_labels(labels):
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(model_path('class_labels.json'), 'w') as labels_file:
        json.dump(labels, labels_file)


def get_dataset_class_names(dataset_root):
    if not dataset_root or not os.path.isdir(dataset_root):
        return []
    label_folders = sorted(
        d for d in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, d)) and not d.startswith('.')
    )
    return label_folders

with open(model_path('segmented_model.json'), "r") as json_file:
    loaded_model_json = json_file.read()
    segmented_model = model_from_json(loaded_model_json)
json_file.close()
segmented_model.load_weights(model_path('segmented_weights.h5'))
segmented_model.make_predict_function()

def edgeDetection():
    img = cv2.imread('myimg.png')
    orig = cv2.imread('test1.png')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)[1]
    contours = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0] if len(contours) == 2 else contours[1]
    min_area = 0.95*180*35
    max_area = 1.05*180*35
    result = orig.copy()
    for c in contours:
        area = cv2.contourArea(c)
        cv2.drawContours(result, [c], -1, (0, 0, 255), 10)
        if area > min_area and area < max_area:
            cv2.drawContours(result, [c], -1, (0, 255, 255), 10)
    return result    

def tumorSegmentation(filename):
    global segmented_model
    img = cv2.imread(filename,0)
    img = cv2.resize(img,(64,64), interpolation = cv2.INTER_CUBIC)
    img = img.reshape(1,64,64,1)
    img = (img-127.0)/127.0
    preds = segmented_model.predict(img)
    preds = preds[0]
    print(preds.shape)
    orig = cv2.imread(filename,0)
    orig = cv2.resize(orig,(300,300),interpolation = cv2.INTER_CUBIC)
    cv2.imwrite("test1.png",orig)    
    segmented_image = cv2.resize(preds,(300,300),interpolation = cv2.INTER_CUBIC)
    cv2.imwrite("myimg.png",segmented_image*255)
    edge_detection = edgeDetection()
    return segmented_image*255, edge_detection
    

def uploadDataset(): #function to upload dataset
    global filename
    filename = filedialog.askdirectory(initialdir=".")
    if not filename:
        return
    text.delete('1.0', END)
    text.insert(END,filename+" loaded\n");

def datasetPreprocessing():
    global X
    global Y
    global class_labels
    X = []
    Y = []
    class_labels = []

    if not filename:
        messagebox.showwarning('Dataset Required', 'Upload the dataset folder first.')
        return

    class_labels = get_dataset_class_names(filename)
    if len(class_labels) < 2:
        messagebox.showwarning('Dataset Required', 'Upload a dataset folder containing at least two image classes.')
        return

    save_class_labels(class_labels)

    for class_index, label_name in enumerate(class_labels):
        class_dir = os.path.join(filename, label_name)
        for root, dirs, directory in os.walk(class_dir):
            for name in directory:
                image_path = os.path.join(root, name)
                img = cv2.imread(image_path, 0)
                if img is None:
                    continue
                img = cv2.resize(img, (128, 128))
                im2arr = np.array(img)
                im2arr = im2arr.reshape(128, 128, 1)
                X.append(im2arr)
                Y.append(class_index)

    X = np.asarray(X)
    Y = np.asarray(Y)
    np.save(model_path('myimg_data.txt'), X)
    np.save(model_path('myimg_label.txt'), Y)
    if len(X) == 0 or len(X) != len(Y):
        messagebox.showwarning('Dataset Error', 'No matching images were loaded. Check that the classes contain images.')
        return
    text.insert(END, "Total number of images found in dataset : " + str(len(X)) + "\n")
    text.insert(END, "Total number of classes : " + str(len(set(Y))) + "\n")
    text.insert(END, "Class labels found in dataset : " + str(class_labels) + "\n\n")

def runSVM():
    global comparison_results, X, Y
    if len(X) == 0 or len(Y) == 0 or len(X) != len(Y):
        messagebox.showwarning('Preprocessing Required', 'Upload the dataset and run Dataset Preprocessing first.')
        return
    XX = extract_svm_features(X)
    test_indices = shared_test_indices(Y)
    train_indices = np.setdiff1d(np.arange(len(Y)), test_indices)
    svm_cls = fit_svm_classifier(XX[train_indices], Y[train_indices])
    probabilities = svm_cls.predict_proba(XX[test_indices])
    predict = svm_cls.classes_[np.argmax(probabilities, axis=1)]
    acc1 = accuracy_score(Y[test_indices], predict) * 100
    comparison_results['SVM Accuracy'] = acc1
    save_evaluation('SVM', Y[test_indices], probabilities, predict, class_labels)
    text.insert(END,"SVM Bone Tumor Prediction Accuracy on Test Images : "+str(acc1)+"\n")


def prepare_rgb_images(image_array):
    if image_array.shape[-1] == 1:
        return np.repeat(image_array, 3, axis=-1)
    return image_array


def keras_json_default(value):
    if hasattr(value, 'numpy'):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def train_transfer_model(model_name, base_model_factory):
    global accuracy, comparison_results
    global classifier
    global X, Y, class_labels

    class_labels = load_saved_class_labels()
    if not class_labels:
        class_labels = get_dataset_class_names(filename)
        if not class_labels:
            messagebox.showwarning('Preprocessing Required', 'Upload the dataset and run Dataset Preprocessing first.')
            return

    if len(X) == 0 or len(Y) == 0 or len(X) != len(Y):
        messagebox.showwarning('Preprocessing Required', 'Upload the dataset and run Dataset Preprocessing first.')
        return

    model_images = prepare_model_inputs(model_name, X)
    Y_arr = np.asarray(Y)
    num_classes = len(class_labels)
    YY = to_categorical(Y_arr, num_classes=num_classes)

    labels = np.asarray(Y_arr)
    test_indices = shared_test_indices(labels)
    train_indices, validation_indices = shared_train_validation_indices(labels, test_indices)
    x_train = model_images[train_indices]
    y_train = YY[train_indices]
    x_validation = model_images[validation_indices]
    y_validation = YY[validation_indices]

    history_path = training_history_path(model_name)
    model_json_path = model_path(f'{model_name.lower()}.json')
    model_weights_path = model_path(f'{model_name.lower()}_weights.h5')
    can_reuse = all(os.path.exists(path) for path in (history_path, model_json_path, model_weights_path))
    if can_reuse:
        try:
            with open(model_json_path, 'r', encoding='utf-8') as model_file:
                classifier = model_from_json(model_file.read())
            classifier.load_weights(model_weights_path)
        except Exception:
            can_reuse = False

    if not can_reuse:
        base_model = base_model_factory(weights='imagenet', include_top=False, input_shape=(128, 128, 3), pooling='avg')
        inputs = Input(shape=(128, 128, 3))
        x = base_model(inputs)
        x = Dense(256, activation='relu')(x)
        outputs = Dense(num_classes, activation='softmax')(x)
        classifier = Model(inputs=inputs, outputs=outputs)

        for layer in base_model.layers:
            layer.trainable = False
    else:
        # Reuse the existing pretrained backbone but retrain its classification
        # head with the corrected model-specific input scaling and stratified split.
        for layer in classifier.layers:
            if len(layer.trainable_weights) and layer.name.lower().startswith(('resnet', 'efficientnet', 'mobilenet')):
                layer.trainable = False

    classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, min_lr=1e-6, verbose=1),
    ]
    hist = classifier.fit(
        x_train, y_train, batch_size=16, epochs=30,
        validation_data=(x_validation, y_validation), shuffle=True,
        verbose=2, callbacks=callbacks,
    )

    classifier.save_weights(model_weights_path)
    save_training_history(model_name, hist.history)

    try:
        model_json = json.dumps(classifier._updated_config(), default=keras_json_default, indent=2)
    except (TypeError, ValueError) as error:
        text.insert(END, f'{model_name} weights and training history were saved, but Keras could not serialize the model definition: {error}\n')
    else:
        with open(model_json_path, 'w') as json_file:
            json_file.write(model_json)

    with open(training_history_path(model_name), 'rb') as f:
        data = pickle.load(f)
    probabilities = classifier.predict(model_images[test_indices], verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    save_evaluation(model_name, labels[test_indices], probabilities, predictions, class_labels)
    accuracy = accuracy_score(labels[test_indices], predictions) * 100.0
    comparison_results[f'{model_name} Accuracy'] = accuracy
    text.insert(END, f'\n\n{model_name} Bone Tumor Model Generated.\n\n')
    text.insert(END, f'{model_name} Bone Tumor Prediction Accuracy on Test Images : {str(accuracy)}\n')


def trainTumorDetectionModel():
    global accuracy, comparison_results
    global classifier
    global X, Y, class_labels

    class_labels = load_saved_class_labels()
    if not class_labels:
        class_labels = get_dataset_class_names(filename)
        if not class_labels:
            messagebox.showwarning('Preprocessing Required', 'Upload the dataset and run Dataset Preprocessing first.')
            return

    if len(X) == 0 or len(Y) == 0 or len(X) != len(Y):
        messagebox.showwarning('Preprocessing Required', 'Upload the dataset and run Dataset Preprocessing first.')
        return

    X = np.asarray(X)
    Y = np.asarray(Y)
    num_classes = len(class_labels)
    YY = to_categorical(Y, num_classes=num_classes)

    test_indices = shared_test_indices(Y)
    train_indices, validation_indices = shared_train_validation_indices(Y, test_indices)
    x_train = X[train_indices]
    y_train = YY[train_indices]
    x_validation = X[validation_indices]
    y_validation = YY[validation_indices]

    should_retrain = True
    if os.path.exists(model_path('model.json')):
        try:
            with open(model_path('model.json'), "r") as json_file:
                loaded_model_json = json_file.read()
            classifier = model_from_json(loaded_model_json)
            classifier.load_weights(model_path('model_weights.h5'))
            classifier.make_predict_function()
            # Always retrain with the stratified train/validation partition below.
            should_retrain = True
        except Exception:
            should_retrain = True

    if should_retrain:
        classifier = Sequential()
        classifier.add(RandomFlip('horizontal', input_shape=(128, 128, 1)))
        classifier.add(RandomRotation(0.025))
        classifier.add(RandomZoom(0.08))
        classifier.add(Convolution2D(32, (3, 3), activation = 'relu'))
        classifier.add(MaxPooling2D(pool_size = (2, 2)))
        classifier.add(Convolution2D(32, (3, 3), activation = 'relu'))
        classifier.add(MaxPooling2D(pool_size = (2, 2)))
        classifier.add(Flatten())
        classifier.add(Dense(units = 128, activation = 'relu'))
        classifier.add(Dropout(0.35))
        classifier.add(Dense(units = num_classes, activation = 'softmax'))
        print(classifier.summary())
        classifier.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, min_lr=1e-6, verbose=1),
        ]
        hist = classifier.fit(
            x_train, y_train, batch_size=16, epochs=30,
            validation_data=(x_validation, y_validation), shuffle=True,
            verbose=2, callbacks=callbacks,
        )
        classifier.save_weights(model_path('model_weights.h5'))
        model_json = classifier.to_json()
        with open(model_path('model.json'), "w") as json_file:
            json_file.write(model_json)
        save_training_history('CNN', hist.history)

    history_file = training_history_path('CNN')
    if not os.path.exists(history_file) and os.path.exists(model_path('history.pckl')):
        # Preserve compatibility with histories saved by earlier project versions.
        with open(model_path('history.pckl'), 'rb') as f:
            save_training_history('CNN', pickle.load(f))
    with open(history_file, 'rb') as f:
        data = pickle.load(f)
    probabilities = classifier.predict(X[test_indices], verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    save_evaluation('CNN', Y[test_indices], probabilities, predictions, class_labels)
    accuracy = accuracy_score(Y[test_indices], predictions) * 100.0
    comparison_results['CNN Accuracy'] = accuracy
    text.insert(END,'\n\nCNN Bone Tumor Model Generated. See black console to view layers of CNN\n\n')
    text.insert(END,"CNN Bone Tumor Prediction Accuracy on Test Images : "+str(accuracy)+"\n")


def trainResNet50Model():
    train_transfer_model('ResNet50', lambda **kwargs: ResNet50(**kwargs))


def trainEfficientNetModel():
    train_transfer_model('EfficientNet', lambda **kwargs: EfficientNetB0(**kwargs))


def trainMobileNetV2Model():
    train_transfer_model('MobileNetV2', lambda **kwargs: MobileNetV2(**kwargs))


def tumorClassification():
    global class_labels
    class_labels = load_saved_class_labels()
    if not class_labels:
        class_labels = get_dataset_class_names(filename)
    if classifier is None:
        messagebox.showwarning('CNN Model Required', 'Run Trained CNN Bone Tumor Detection Model first.')
        return
    image_path = filedialog.askopenfilename(initialdir=os.path.join(BASE_DIR, 'testImages'))
    if not image_path:
        return
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        messagebox.showwarning('Image Error', 'Unable to load the selected image.')
        return
    img = cv2.resize(img, (128, 128))
    img_rgb = prepare_rgb_images(img[..., None]).astype('float32') / 255.0
    XX = np.asarray(img_rgb).reshape(1, 128, 128, 3)

    predicts = classifier.predict(XX)
    cls = int(np.argmax(predicts))
    label = class_labels[cls] if cls < len(class_labels) else 'Unknown'
    is_negative = 'no' in label.lower() or 'normal' in label.lower()
    result_text = 'No tumor detected' if is_negative else 'Tumor detected'
    text.insert(END, f'\nClassification result: {result_text} (class: {label})\n')
    text.insert(END, 'This model output is for educational demonstration only and is not a medical diagnosis.\n')
    if not is_negative:
        text.insert(END, 'Showing the classified X-ray, tumor segmentation mask, and edge-detection image.\n')
    text.see(END)
    if is_negative:
        img = cv2.imread(image_path)
        img = cv2.resize(img, (800, 500))
        cv2.putText(img, result_text + ' : ' + label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow('Classification Result : ' + label, img)
        cv2.waitKey(0)
    else:
        segmented_image, edge_image = tumorSegmentation(image_path)
        img = cv2.imread(image_path)
        img = cv2.resize(img, (800, 500))
        cv2.putText(img, result_text + ' : ' + label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow('Classification Result : ' + label, img)
        cv2.imshow("Tumor Segmented Image", segmented_image)
        cv2.imshow("Edge Detected Image", edge_image)
        cv2.waitKey(0)
        
        
        

def graph():
    """Show all model training and SVM plots together, excluding comparison."""
    histories = {}
    for model_name in MODEL_SPECS:
        history_path = training_history_path(model_name)
        if model_name == 'CNN' and not os.path.exists(history_path):
            history_path = model_path('history.pckl')
        if not os.path.exists(history_path):
            messagebox.showwarning('Training History Missing', f'Train {model_name} first to save its history.')
            return
        try:
            with open(history_path, 'rb') as history_file:
                histories[model_name] = pickle.load(history_file)
        except (OSError, pickle.PickleError, EOFError, TypeError) as error:
            messagebox.showerror('History Error', f'Unable to load {model_name} history: {error}')
            return
        if any(key not in histories[model_name] for key in ('accuracy', 'val_accuracy', 'loss', 'val_loss')):
            messagebox.showwarning('History Incomplete', f'{model_name} history needs training and validation metrics. Retrain it first.')
            return

    try:
        if len(X) == 0 or len(Y) == 0:
            load_saved_preprocessed_dataset()
        evaluate_saved_models()
        svm_result = load_evaluation('SVM')
    except (OSError, ValueError, KeyError, FileNotFoundError, RuntimeError) as error:
        messagebox.showwarning('SVM Evaluation Missing', f'Run SVM training first. {error}')
        return

    figure, axes = plt.subplots(
        4, 3, figsize=(14, 11), dpi=85, constrained_layout=True,
        facecolor='white'
    )
    model_names = list(MODEL_SPECS)
    colors = {'train': '#0072B2', 'validation': '#D55E00'}
    for row, model_name in enumerate(model_names):
        history = histories[model_name]
        epochs = np.arange(1, len(history['accuracy']) + 1)

        accuracy_axis = axes[row, 0]
        accuracy_axis.plot(epochs, np.asarray(history['accuracy']) * 100, color=colors['train'], marker='o', markersize=3, linewidth=1.4, label='Train')
        accuracy_axis.plot(epochs, np.asarray(history['val_accuracy']) * 100, color=colors['validation'], marker='s', markersize=3, linewidth=1.4, linestyle='--', label='Validation')
        accuracy_axis.set_title(f'{model_name} accuracy', fontsize=10, pad=5)
        accuracy_axis.set_xlabel('Epoch', fontsize=8)
        accuracy_axis.set_ylabel('Accuracy (%)', fontsize=8)
        accuracy_axis.set_ylim(0, 100)
        accuracy_axis.set_xticks(epochs)
        accuracy_axis.tick_params(labelsize=7)
        accuracy_axis.grid(True, alpha=0.25)
        accuracy_axis.legend(fontsize=7, loc='best', frameon=True)

        loss_axis = axes[row, 1]
        loss_axis.plot(epochs, history['loss'], color=colors['train'], marker='o', markersize=3, linewidth=1.4, label='Train')
        loss_axis.plot(epochs, history['val_loss'], color=colors['validation'], marker='s', markersize=3, linewidth=1.4, linestyle='--', label='Validation')
        loss_axis.set_title(f'{model_name} loss', fontsize=10, pad=5)
        loss_axis.set_xlabel('Epoch', fontsize=8)
        loss_axis.set_ylabel('Loss', fontsize=8)
        loss_axis.set_xticks(epochs)
        loss_axis.tick_params(labelsize=7)
        loss_axis.grid(True, alpha=0.25)
        loss_axis.legend(fontsize=7, loc='best', frameon=True)

    y_true = svm_result['y_true']
    y_pred = svm_result['y_pred']
    probabilities = svm_result['probabilities']
    class_names = svm_result['class_names'].tolist()

    cm_axis = axes[0, 2]
    cm = confusion_matrix(y_true, y_pred)
    cm_axis.imshow(cm, cmap='Blues')
    cm_axis.set_title('SVM confusion matrix', fontsize=10, pad=5)
    cm_axis.set_xlabel('Predicted class', fontsize=8)
    cm_axis.set_ylabel('True class', fontsize=8)
    cm_axis.set_xticks(range(len(class_names)), class_names, rotation=20, fontsize=7)
    cm_axis.set_yticks(range(len(class_names)), class_names, fontsize=7)
    for (row, column), value in np.ndenumerate(cm):
        cm_axis.text(column, row, str(value), ha='center', va='center', fontsize=8)

    roc_axis = axes[1, 2]
    if probabilities.shape[1] == 2:
        positive_class = np.unique(y_true)[1]
        fpr, tpr, _ = roc_curve(y_true, probabilities[:, 1], pos_label=positive_class)
        auc_value = roc_auc_score(y_true, probabilities[:, 1])
        roc_axis.plot(fpr, tpr, color='#0072B2', linewidth=1.6, label=f'AUC = {auc_value:.3f}')
    else:
        auc_value = roc_auc_score(y_true, probabilities, multi_class='ovr', average='macro')
        for class_index, class_name in enumerate(class_names):
            class_true = (y_true == class_index).astype(int)
            if len(np.unique(class_true)) == 2:
                fpr, tpr, _ = roc_curve(class_true, probabilities[:, class_index])
                roc_axis.plot(fpr, tpr, linewidth=1.3, label=class_name)
    roc_axis.plot([0, 1], [0, 1], linestyle=':', color='gray', linewidth=1)
    roc_axis.set_title('SVM ROC curve', fontsize=10, pad=5)
    roc_axis.set_xlabel('False positive rate', fontsize=8)
    roc_axis.set_ylabel('True positive rate', fontsize=8)
    roc_axis.tick_params(labelsize=7)
    roc_axis.grid(True, alpha=0.25)
    roc_axis.legend(fontsize=7, loc='lower right')

    metric_axis = axes[2, 2]
    svm_metrics = metric_values(y_true, y_pred, probabilities)
    metric_names = ['Precision', 'Recall', 'F1-score']
    metric_bars = metric_axis.barh(metric_names, [svm_metrics[name] for name in metric_names], color=['#0072B2', '#009E73', '#D55E00'])
    metric_axis.set_title('SVM test metrics', fontsize=10, pad=5)
    metric_axis.set_xlabel('Score (%)', fontsize=8)
    metric_axis.set_xlim(0, 110)
    metric_axis.tick_params(labelsize=7)
    metric_axis.grid(True, axis='x', alpha=0.25)
    for bar, name in zip(metric_bars, metric_names):
        metric_axis.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, f'{svm_metrics[name]:.1f}', va='center', fontsize=7)

    learning_axis = axes[3, 2]
    try:
        sizes, train_scores, validation_scores = svm_learning_curve_data()
    except (ValueError, IndexError) as error:
        learning_axis.text(0.5, 0.5, str(error), ha='center', va='center', wrap=True, fontsize=8)
        learning_axis.set_axis_off()
    else:
        learning_axis.plot(sizes, train_scores.mean(axis=1) * 100, marker='o', markersize=3, linewidth=1.4, label='Train')
        learning_axis.plot(sizes, validation_scores.mean(axis=1) * 100, marker='s', markersize=3, linewidth=1.4, label='Cross-validation')
        learning_axis.set_title('SVM learning curve', fontsize=10, pad=5)
        learning_axis.set_xlabel('Training samples', fontsize=8)
        learning_axis.set_ylabel('Accuracy (%)', fontsize=8)
        learning_axis.set_ylim(0, 100)
        learning_axis.tick_params(labelsize=7)
        learning_axis.grid(True, alpha=0.25)
        learning_axis.legend(fontsize=7, loc='best')

    figure.suptitle('Model Training and SVM Evaluation', fontsize=14, fontweight='bold')
    output_dir = graph_output_dir('AllModels')
    figure.savefig(os.path.join(output_dir, 'all_models_training_and_svm.png'), dpi=300, bbox_inches='tight', facecolor='white')
    figure.savefig(os.path.join(output_dir, 'all_models_training_and_svm.pdf'), bbox_inches='tight', facecolor='white')
    figure.show()


def graph_output_dir(model_name):
    path = os.path.join(GRAPH_DIR, model_name)
    os.makedirs(path, exist_ok=True)
    return path


def show_and_save_figure(figure, model_name, filename):
    output_dir = graph_output_dir(model_name)
    figure.savefig(os.path.join(output_dir, filename + '.png'), dpi=300, bbox_inches='tight', facecolor='white')
    figure.savefig(os.path.join(output_dir, filename + '.pdf'), bbox_inches='tight', facecolor='white')
    figure.show()


def submit_graph_job(function, *args):
    # Matplotlib GUI figures must be created on the Tk main thread. Background
    # jobs are used only for model inference/metric calculation where required.
    try:
        return function(*args)
    except Exception as error:
        messagebox.showerror('Graph Error', str(error))


def submit_evaluation_graph(draw_function):
    def finish_evaluation(completed):
        error = completed.exception()
        if error is not None:
            main.after(0, messagebox.showerror, 'Graph Error', str(error))
        else:
            main.after(0, draw_function)
    future = graph_executor.submit(evaluate_models_for_graphs)
    future.add_done_callback(finish_evaluation)
    return future


def open_training_graph(model_name):
    history_path = training_history_path(model_name)
    if model_name == 'CNN' and not os.path.exists(history_path):
        history_path = model_path('history.pckl')
    if not os.path.exists(history_path):
        messagebox.showwarning('Training History Missing', f'Train {model_name} first to save its history.')
        return
    try:
        with open(history_path, 'rb') as history_file:
            data = pickle.load(history_file)
    except (OSError, pickle.PickleError, EOFError, TypeError) as error:
        messagebox.showerror('History Error', f'Unable to load {model_name} history: {error}')
        return
    required = ('accuracy', 'val_accuracy', 'loss', 'val_loss')
    if any(key not in data for key in required):
        messagebox.showwarning('History Incomplete', f'{model_name} history does not contain both training and validation metrics. Retrain the model to generate this graph.')
        return

    epochs = np.arange(1, len(data['accuracy']) + 1)
    figure, accuracy_axis = plt.subplots(figsize=(9, 5.5), dpi=150, constrained_layout=True, facecolor='white')
    accuracy_axis.plot(epochs, np.asarray(data['accuracy']) * 100, color='#0072B2', marker='o', linewidth=2, markersize=6, label='Training accuracy')
    accuracy_axis.plot(epochs, np.asarray(data['val_accuracy']) * 100, color='#D55E00', marker='s', linestyle='--', linewidth=2, markersize=6, label='Validation accuracy')
    accuracy_axis.set_title(f'{model_name} Training and Validation Accuracy', fontsize=13, pad=10)
    accuracy_axis.set_xlabel('Epoch', fontsize=11)
    accuracy_axis.set_ylabel('Accuracy (%)', fontsize=11)
    accuracy_axis.set_ylim(0, 100)
    accuracy_axis.set_xticks(epochs)
    accuracy_axis.grid(True, alpha=0.3)
    accuracy_axis.tick_params(axis='both', labelsize=10)
    accuracy_axis.legend(fontsize=10, frameon=True, loc='best')
    figure.suptitle(f'{model_name} Accuracy by Epoch', fontsize=14, fontweight='bold')
    show_and_save_figure(figure, model_name, f'{model_name.lower()}_accuracy')

    figure, loss_axis = plt.subplots(figsize=(9, 5.5), dpi=150, constrained_layout=True, facecolor='white')
    loss_axis.plot(epochs, data['loss'], color='#009E73', marker='o', linewidth=2, markersize=6, label='Training loss')
    loss_axis.plot(epochs, data['val_loss'], color='#CC79A7', marker='s', linestyle='--', linewidth=2, markersize=6, label='Validation loss')
    loss_axis.set_title(f'{model_name} Training and Validation Loss', fontsize=13, pad=10)
    loss_axis.set_xlabel('Epoch', fontsize=11)
    loss_axis.set_ylabel('Loss', fontsize=11)
    loss_axis.set_xticks(epochs)
    loss_axis.grid(True, alpha=0.3)
    loss_axis.tick_params(axis='both', labelsize=10)
    loss_axis.legend(fontsize=10, frameon=True, loc='best')
    figure.suptitle(f'{model_name} Loss by Epoch', fontsize=14, fontweight='bold')
    show_and_save_figure(figure, model_name, f'{model_name.lower()}_loss')


def metric_values(y_true, y_pred, probabilities):
    if np.asarray(probabilities).shape[1] == 2:
        auc_value = roc_auc_score(y_true, np.asarray(probabilities)[:, 1])
    else:
        auc_value = roc_auc_score(y_true, probabilities, multi_class='ovr', average='macro')
    return {
        'Accuracy': accuracy_score(y_true, y_pred) * 100,
        'Precision': precision_score(y_true, y_pred, average='macro', zero_division=0) * 100,
        'Recall': recall_score(y_true, y_pred, average='macro', zero_division=0) * 100,
        'F1-score': f1_score(y_true, y_pred, average='macro', zero_division=0) * 100,
        'ROC-AUC': auc_value * 100,
    }


def load_evaluation(model_name):
    path = model_path(f'{model_name.lower()}_evaluation.npz')
    if not os.path.exists(path):
        raise FileNotFoundError(f'{model_name} test predictions are missing. Train/evaluate it on the current dataset first.')
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def svm_evaluation_graphs():
    try:
        if not os.path.exists(model_path('svm_evaluation.npz')):
            if len(X) == 0 or len(Y) == 0:
                load_saved_preprocessed_dataset()
            evaluate_saved_models()
        evaluation = load_evaluation('SVM')
        y_true = evaluation['y_true']
        y_pred = evaluation['y_pred']
        probabilities = evaluation['probabilities']
        class_names = evaluation['class_names'].tolist()
    except (OSError, ValueError, KeyError, FileNotFoundError) as error:
        messagebox.showwarning('SVM Evaluation Missing', str(error))
        return

    cm = confusion_matrix(y_true, y_pred)
    figure, axis = plt.subplots(figsize=(8, 7), dpi=100, constrained_layout=True, facecolor='white')
    display = metrics.ConfusionMatrixDisplay(cm, display_labels=class_names)
    display.plot(ax=axis, cmap='Blues', colorbar=False, values_format='d')
    axis.set_title('SVM Confusion Matrix', fontsize=16, pad=14)
    show_and_save_figure(figure, 'SVM', 'svm_confusion_matrix')

    figure, axis = plt.subplots(figsize=(8, 7), dpi=100, constrained_layout=True, facecolor='white')
    if probabilities.shape[1] == 2 and len(np.unique(y_true)) == 2:
        positive_class = np.unique(y_true)[1]
        fpr, tpr, _ = roc_curve(y_true, probabilities[:, 1], pos_label=positive_class)
        auc_value = roc_auc_score(y_true, probabilities[:, 1])
        axis.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {auc_value:.4f})')
    else:
        auc_value = roc_auc_score(y_true, probabilities, multi_class='ovr', average='macro')
        for class_index, class_name in enumerate(class_names):
            class_true = (y_true == class_index).astype(int)
            if len(np.unique(class_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(class_true, probabilities[:, class_index])
            axis.plot(fpr, tpr, linewidth=1.8, label=f'{class_name}')
    axis.plot([0, 1], [0, 1], linestyle=':', color='gray', label='Chance')
    axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='False Positive Rate', ylabel='True Positive Rate')
    axis.set_title(f'SVM ROC Curve (macro AUC = {auc_value:.4f})', fontsize=15, pad=14)
    axis.grid(True, alpha=0.3)
    axis.legend(loc='lower right', fontsize=10)
    show_and_save_figure(figure, 'SVM', 'svm_roc_auc')

    values = metric_values(y_true, y_pred, probabilities)
    figure, axis = plt.subplots(figsize=(8, 5), dpi=100, constrained_layout=True, facecolor='white')
    names = ['Precision', 'Recall', 'F1-score']
    bars = axis.barh(names, [values[name] for name in names], color=['#0072B2', '#009E73', '#D55E00'])
    axis.set_xlim(0, 105)
    axis.set_xlabel('Score (%)')
    axis.set_title('SVM Test Precision, Recall and F1-score', fontsize=14, pad=12)
    axis.grid(True, axis='x', alpha=0.3)
    for bar, name in zip(bars, names):
        axis.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, f"{values[name]:.2f}%", va='center', fontsize=10)
    show_and_save_figure(figure, 'SVM', 'svm_precision_recall_f1')


def svm_learning_curve_data():
    if len(X) == 0 or len(Y) == 0:
        load_saved_preprocessed_dataset()
    features = np.asarray(X).reshape(len(X), -1)[:, :100]
    labels = np.asarray(Y)
    minimum_class_size = int(np.bincount(labels).min())
    folds = min(5, minimum_class_size)
    if folds < 2:
        raise ValueError('Each class needs at least two samples for a stratified learning curve.')
    estimator = svm.SVC()
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    splits = list(splitter.split(features, labels))
    smallest_fold_training_size = min(len(train) for train, _ in splits)
    min_per_class = max(2, int(smallest_fold_training_size * 0.2 / 2))
    max_per_class = smallest_fold_training_size // 2
    if max_per_class < min_per_class:
        raise ValueError('Not enough training samples per class for a stable learning curve.')
    per_class_sizes = np.unique(np.linspace(min_per_class, max_per_class, 5).astype(int))
    train_scores = []
    validation_scores = []
    sample_sizes = []
    for per_class in per_class_sizes:
        fold_train_scores = []
        fold_validation_scores = []
        for train_indices, validation_indices in splits:
            selected = []
            for label in np.unique(labels):
                label_indices = train_indices[labels[train_indices] == label]
                selected.extend(label_indices[:per_class])
            selected = np.asarray(selected, dtype=int)
            estimator.fit(features[selected], labels[selected])
            fold_train_scores.append(estimator.score(features[selected], labels[selected]))
            fold_validation_scores.append(estimator.score(features[validation_indices], labels[validation_indices]))
        train_scores.append(fold_train_scores)
        validation_scores.append(fold_validation_scores)
        sample_sizes.append(len(selected))
    sizes = np.asarray(sample_sizes)
    train_scores = np.asarray(train_scores)
    validation_scores = np.asarray(validation_scores)
    return sizes, train_scores, validation_scores


def svm_learning_curve_graph():
    try:
        sizes, train_scores, validation_scores = svm_learning_curve_data()
    except (ValueError, IndexError) as error:
        messagebox.showwarning('Learning Curve Unavailable', str(error))
        return
    figure, axis = plt.subplots(figsize=(8, 6), dpi=100, constrained_layout=True, facecolor='white')
    axis.plot(sizes, train_scores.mean(axis=1) * 100, marker='o', linewidth=2, label='Training accuracy')
    axis.fill_between(sizes, train_scores.mean(axis=1)*100-train_scores.std(axis=1)*100, train_scores.mean(axis=1)*100+train_scores.std(axis=1)*100, alpha=0.15)
    axis.plot(sizes, validation_scores.mean(axis=1) * 100, marker='s', linewidth=2, label='Cross-validation accuracy')
    axis.fill_between(sizes, validation_scores.mean(axis=1)*100-validation_scores.std(axis=1)*100, validation_scores.mean(axis=1)*100+validation_scores.std(axis=1)*100, alpha=0.15)
    axis.set(xlabel='Number of training samples', ylabel='Accuracy (%)', ylim=(0, 100))
    axis.set_title('SVM Learning Curve', fontsize=15, pad=14)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=10)
    show_and_save_figure(figure, 'SVM', 'svm_learning_curve')


def accgraph():
    try:
        if len(X) == 0 or len(Y) == 0:
            load_saved_preprocessed_dataset()
        evaluate_saved_models()
        evaluations = {name: load_evaluation(name) for name in COMPARISON_MODELS}
        reference = evaluations['CNN']['y_true']
        for model_name, result in evaluations.items():
            if not np.array_equal(reference, result['y_true']):
                raise ValueError(f'{model_name} evaluation uses a different test split. Retrain/evaluate all five models.')
        values = {name: metric_values(result['y_true'], result['y_pred'], result['probabilities']) for name, result in evaluations.items()}
    except (OSError, ValueError, KeyError, FileNotFoundError) as error:
        messagebox.showwarning('Comparison Metrics Missing', str(error))
        return
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC-AUC']
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=100, constrained_layout=True, facecolor='white')
    palette = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7']
    for axis, metric_name in zip(axes.flat, metric_names):
        scores = [values[name][metric_name] for name in COMPARISON_MODELS]
        bars = axis.barh(COMPARISON_MODELS, scores, color=palette)
        axis.set_xlim(0, 118)
        axis.set_title(metric_name, fontsize=12, pad=8)
        axis.set_xlabel('Score (%)', fontsize=9)
        axis.grid(True, axis='x', alpha=0.25)
        axis.tick_params(axis='y', labelsize=9)
        for bar, score in zip(bars, scores):
            axis.text(score + 1, bar.get_y() + bar.get_height()/2, f'{score:.1f}', va='center', fontsize=8, clip_on=True)
    axes.flat[-1].set_visible(False)
    figure.suptitle('Bone Tumor Classifier Comparison on Shared Test Set', fontsize=15, fontweight='bold')
    show_and_save_figure(figure, 'Comparison', 'model_comparison_dashboard')

def load_rag_documents():
    """Load local knowledge and project notes as retrieval chunks."""
    documents = []
    if os.path.isfile(KNOWLEDGE_PATH):
        with open(KNOWLEDGE_PATH, 'r', encoding='utf-8') as knowledge_file:
            documents.extend(
                chunk.strip() for chunk in knowledge_file.read().split('\n\n')
                if chunk.strip()
            )
    documents.extend([
        'Project workflow: select a dataset folder containing one subfolder per class, use Dataset Preprocessing to load grayscale images resized to 128 by 128, then train a model. The application includes SVM, CNN, ResNet50, EfficientNet, and MobileNetV2 options.',
        'Project classification: the trained classifier predicts one of the dataset folder labels. The segmentation display uses a separately saved segmentation model. Dataset labels and trained model files are stored in the Model folder.',
        'Project limitations: reported training accuracy is not a clinical validation result. The model is a student project and must not be used to diagnose, rule out, or decide treatment for cancer. A qualified radiologist or clinician must interpret medical images.'
    ])
    return documents


def retrieve_rag_context(question, documents, limit=3):
    if not documents:
        return []
    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(documents + [question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    best = np.argsort(scores)[::-1][:limit]
    return [documents[index] for index in best if scores[index] > 0]


def generate_rag_answer(question, context):
    """Generate an answer with a configured OpenAI-compatible chat endpoint."""
    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        return ('I found these relevant notes, but no language model is configured to '
                'write a generated answer. Set OPENAI_API_KEY (and optionally '
                'OPENAI_BASE_URL / OPENAI_MODEL) to enable generation.\n\n' +
                '\n\n'.join(context))

    base_url = os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
    model_name = os.environ.get('OPENAI_MODEL', 'gpt-4o-mini')
    payload = {
        'model': model_name,
        'temperature': 0.2,
        'messages': [
            {'role': 'system', 'content': (
                'Answer using only the supplied retrieved context. If it does not '
                'contain the answer, say so. This is an educational bone tumor '
                'project, not a medical diagnostic tool. Do not diagnose or '
                'recommend treatment; advise consultation with a qualified clinician.'
            )},
            {'role': 'user', 'content': 'Retrieved context:\n' + '\n\n'.join(context) +
             '\n\nQuestion: ' + question}
        ]
    }
    request = urllib.request.Request(
        base_url + '/chat/completions',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Authorization': 'Bearer ' + api_key, 'Content-Type': 'application/json'},
        method='POST'
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        result = json.loads(response.read().decode('utf-8'))
    return result['choices'][0]['message']['content'].strip()


def submit_chat_question(event=None):
    question = chat_input.get().strip()
    if not question:
        return
    chat_input.delete(0, END)
    chat_history.config(state=NORMAL)
    chat_history.insert(END, 'You: ' + question + '\n\n')
    chat_history.insert(END, 'Assistant: Searching local knowledge for: ' + question + '\n\n')
    chat_history.see(END)
    chat_history.config(state=DISABLED)
    threading.Thread(target=answer_chat_question, args=(question,), daemon=True).start()


def answer_chat_question(question):
    try:
        context = retrieve_rag_context(question, load_rag_documents())
        if not context:
            answer = 'I could not find relevant information in the local knowledge base.'
        else:
            answer = generate_rag_answer(question, context)
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as error:
        answer = 'Chat request failed: ' + str(error)
    except Exception as error:
        answer = 'Chat request failed: ' + str(error)
    main.after(0, show_chat_answer, answer)


def show_chat_answer(answer):
    chat_history.config(state=NORMAL)
    # Replace the temporary status line with the completed response.
    status = 'Assistant: Searching local knowledge for: '
    start = chat_history.search(status, '1.0', backwards=True, stopindex='1.0')
    if start:
        line_end = chat_history.index(f'{start} lineend + 1c')
        chat_history.delete(start, line_end)
    chat_history.insert(END, 'Assistant: ' + answer + '\n\n')
    chat_history.see(END)
    chat_history.config(state=DISABLED)

font = ('times', 16, 'bold')
title = Label(main, text='Identifying Bone Tumor using Radiographs')
title.config(bg='darkviolet', fg='gold')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 12, 'bold')
text=Text(main,height=20,width=150)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50,y=120)
text.config(font=font1)


font1 = ('times', 12, 'bold')
uploadButton = Button(main, text="Upload Tumor Radiographs Dataset", command=uploadDataset)
uploadButton.place(x=50,y=550)
uploadButton.config(font=font1)  

preprocessButton = Button(main, text="Dataset Preprocessing & Features Extraction", command=datasetPreprocessing)
preprocessButton.place(x=430,y=550)
preprocessButton.config(font=font1)

cnnButton = Button(main, text="Trained SVM Bone Tumor Detection Model", command=runSVM)
cnnButton.place(x=810,y=550)
cnnButton.config(font=font1) 

cnnButton = Button(main, text="Trained CNN Bone Tumor Detection Model", command=trainTumorDetectionModel)
cnnButton.place(x=50,y=600)
cnnButton.config(font=font1) 

resnetButton = Button(main, text="Trained ResNet50 Model", command=trainResNet50Model)
resnetButton.place(x=430,y=600)
resnetButton.config(font=font1)

efficientButton = Button(main, text="Trained EfficientNet Model", command=trainEfficientNetModel)
efficientButton.place(x=810,y=600)
efficientButton.config(font=font1)

mobilenetButton = Button(main, text="Trained MobileNetV2 Model", command=trainMobileNetV2Model)
mobilenetButton.place(x=50,y=650)
mobilenetButton.config(font=font1)

classifyButton = Button(main, text="Bone Tumor Segmentation & Classification", command=tumorClassification)
classifyButton.place(x=430,y=650)
classifyButton.config(font=font1)

graphButton = Button(main, text="Training Accuracy Graph", command=lambda: submit_graph_job(graph))
graphButton.place(x=810,y=650)
graphButton.config(font=font1)

comparisonGraphButton = Button(main, text="Comparison Graph", command=lambda: submit_evaluation_graph(accgraph))
comparisonGraphButton.place(x=430,y=700)
comparisonGraphButton.config(font=font1)

main.config(bg='turquoise')
# RAG chat is placed in the unused right side of the existing application.
chat_frame = LabelFrame(main, text='Bone Tumor RAG Chatbot', bg='turquoise', font=('times', 12, 'bold'))
chat_frame.place(x=945, y=120, width=330, height=400)
chat_frame.pack_propagate(False)
chat_history = Text(chat_frame, wrap=WORD, state=DISABLED, font=('Arial', 10), height=10)
chat_history.pack(fill=BOTH, expand=True, padx=6, pady=6)
chat_input = Entry(chat_frame, font=('Arial', 10))
chat_input.pack(fill=tkinter.X, padx=6, pady=0)
chat_input.bind('<Return>', submit_chat_question)
chat_send = Button(chat_frame, text='Ask', command=submit_chat_question, font=('Arial', 10, 'bold'))
chat_send.pack(anchor=E, padx=6, pady=0)
chat_history.config(state=NORMAL)
chat_history.insert(END, 'Ask about the project workflow or bone tumor basics.\n\n')
chat_history.insert(END, 'Medical note: this chatbot and classifier are educational, not diagnostic tools.\n\n')
chat_history.config(state=DISABLED)
main.mainloop()
