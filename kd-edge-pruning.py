import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Dense, Dropout, Conv2D, Flatten, MaxPooling2D,
                                     BatchNormalization, GlobalAveragePooling2D,
                                     RandomFlip, RandomRotation, RandomZoom)
from tensorflow.keras.optimizers.legacy import Adam

EPOCHS = args.epochs or 50                 # epochs for distillation (student)
LEARNING_RATE = args.learning_rate or 0.0005
ENSURE_DETERMINISM = args.ensure_determinism
BATCH_SIZE = args.batch_size or 32

# ---------------- settings for the experiment ----------------
TEACHER_EPOCHS  = 60      # teacher training
TEMPERATURE     = 4.0     # softens teacher outputs (2-8 is typical)
ALPHA           = 0.3     # weight of hard-label loss, (1-ALPHA) = distillation loss
PRUNE_EPOCHS    = 15      # fine-tuning while pruning
TARGET_SPARSITY = 0.5     # 50% of the weights set to zero

if not ENSURE_DETERMINISM:
    train_dataset = train_dataset.shuffle(buffer_size=BATCH_SIZE*4)
train_dataset = train_dataset.batch(BATCH_SIZE, drop_remainder=False)
validation_dataset = validation_dataset.batch(BATCH_SIZE, drop_remainder=False)

sample_x, _ = next(iter(train_dataset))    # used to build the models

# Edge Impulse adds its own "save best model" callback. It cannot save the Distiller
# wrapper, so we take it out and save the student to the same file ourselves at the end.
print('Edge Impulse callbacks:', [type(c).__name__ for c in callbacks])
ei_checkpoints = [c for c in callbacks if hasattr(c, 'filepath')]
callbacks = [c for c in callbacks if not hasattr(c, 'filepath')]


class KeepBest(tf.keras.callbacks.Callback):
    """Remembers the weights of the epoch with the best val_accuracy and restores them at the end."""
    def __init__(self, target, name):
        super().__init__()
        self.target, self.name = target, name
        self.best, self.best_weights, self.best_epoch = -1.0, None, 0

    def on_epoch_end(self, epoch, logs=None):
        acc = (logs or {}).get('val_accuracy', 0.0)
        if acc > self.best:
            self.best, self.best_weights, self.best_epoch = acc, self.target.get_weights(), epoch + 1

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.target.set_weights(self.best_weights)
            print(f'{self.name}: restored best weights from epoch {self.best_epoch} '
                  f'(val_accuracy {self.best:.4f})')


# =============================================================
# STAGE 1a: train a bigger TEACHER model
# =============================================================
teacher = Sequential([
    # data augmentation (only active during training, only in the teacher)
    RandomFlip('horizontal'), RandomRotation(0.1), RandomZoom(0.1),
    Conv2D(32, 3, padding='same', activation='relu'), BatchNormalization(momentum=0.9),
    Conv2D(32, 3, padding='same', activation='relu'), MaxPooling2D(2, padding='same'),
    Conv2D(64, 3, padding='same', activation='relu'), BatchNormalization(momentum=0.9),
    Conv2D(64, 3, padding='same', activation='relu'), MaxPooling2D(2, padding='same'),
    Conv2D(128, 3, padding='same', activation='relu'), BatchNormalization(momentum=0.9),
    MaxPooling2D(2, padding='same'),
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(classes, activation='softmax'),
], name='teacher')
teacher(sample_x)
teacher.compile(loss='categorical_crossentropy',
                optimizer=Adam(learning_rate=0.0005), metrics=['accuracy'])
print('=== Training teacher ===')
teacher.fit(train_dataset, epochs=TEACHER_EPOCHS, validation_data=validation_dataset,
            verbose=2, callbacks=[KeepBest(teacher, 'Teacher')])
_, teacher_acc = teacher.evaluate(validation_dataset, verbose=0)
print(f'Teacher validation accuracy: {teacher_acc:.4f}')
teacher.trainable = False


# =============================================================
# STAGE 1b: KNOWLEDGE DISTILLATION into the small STUDENT
# (same architecture as your base model)
# =============================================================
def build_student():
    m = Sequential(name='student')
    m.add(Conv2D(16, kernel_size=3, kernel_constraint=tf.keras.constraints.MaxNorm(1),
                 padding='same', activation='relu'))
    m.add(MaxPooling2D(pool_size=2, strides=2, padding='same'))
    m.add(Conv2D(32, kernel_size=3, kernel_constraint=tf.keras.constraints.MaxNorm(1),
                 padding='same', activation='relu'))
    m.add(MaxPooling2D(pool_size=2, strides=2, padding='same'))
    m.add(Flatten())
    m.add(Dropout(0.25))
    m.add(Dense(classes, name='y_pred', activation='softmax'))
    return m

student = build_student()
student(sample_x)


def soften(probs, T):
    # softmax(log(p)/T) == softmax(logits/T), so softmax outputs can be used directly
    return tf.nn.softmax(tf.math.log(tf.clip_by_value(probs, 1e-7, 1.0)) / T)


class Distiller(tf.keras.Model):
    def __init__(self, student, teacher, T, alpha):
        super().__init__()
        self.student, self.teacher, self.T, self.alpha = student, teacher, T, alpha
        self.ce = tf.keras.losses.CategoricalCrossentropy()
        self.kld = tf.keras.losses.KLDivergence()
        self.loss_tracker = tf.keras.metrics.Mean(name='loss')
        self.acc = tf.keras.metrics.CategoricalAccuracy(name='accuracy')

    @property
    def metrics(self):
        return [self.loss_tracker, self.acc]

    def train_step(self, data):
        x, y = data
        t_probs = self.teacher(x, training=False)
        with tf.GradientTape() as tape:
            s_probs = self.student(x, training=True)
            hard_loss = self.ce(y, s_probs)
            soft_loss = self.kld(soften(t_probs, self.T), soften(s_probs, self.T)) * self.T ** 2
            loss = self.alpha * hard_loss + (1 - self.alpha) * soft_loss
        grads = tape.gradient(loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.student.trainable_variables))
        self.loss_tracker.update_state(loss)
        self.acc.update_state(y, s_probs)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y = data
        s_probs = self.student(x, training=False)
        self.loss_tracker.update_state(self.ce(y, s_probs))
        self.acc.update_state(y, s_probs)
        return {m.name: m.result() for m in self.metrics}


print('=== Distilling teacher -> student ===')
distiller = Distiller(student, teacher, TEMPERATURE, ALPHA)
distiller.compile(optimizer=Adam(learning_rate=LEARNING_RATE))
callbacks.append(BatchLoggerCallback(BATCH_SIZE, train_sample_count, epochs=EPOCHS,
                                     ensure_determinism=ENSURE_DETERMINISM))
distiller.fit(train_dataset, epochs=EPOCHS, validation_data=validation_dataset,
              verbose=2, callbacks=callbacks + [KeepBest(student, 'Student')])

student.compile(loss='categorical_crossentropy',
                optimizer=Adam(learning_rate=LEARNING_RATE), metrics=['accuracy'])
_, distilled_acc = student.evaluate(validation_dataset, verbose=0)
print(f'Distilled student validation accuracy: {distilled_acc:.4f}')


# =============================================================
# STAGE 2: MAGNITUDE PRUNING (no extra libraries needed)
# Sparsity ramps up gradually, smallest weights are set to zero,
# and the mask is re-applied after every batch.
# =============================================================
class MagnitudePruning(tf.keras.callbacks.Callback):
    def __init__(self, model, target_sparsity, ramp_epochs):
        super().__init__()
        self.kernels = [l.kernel for l in model.layers if isinstance(l, (Conv2D, Dense))]
        self.target = target_sparsity
        self.ramp = max(1, ramp_epochs)
        self.masks = None

    def on_epoch_begin(self, epoch, logs=None):
        sparsity = self.target * min(1.0, (epoch + 1) / self.ramp)
        self.masks = []
        for k in self.kernels:
            w = k.numpy()
            n_zero = int(w.size * sparsity)
            if n_zero == 0:
                mask = np.ones_like(w)
            else:
                threshold = np.sort(np.abs(w).ravel())[n_zero - 1]
                mask = (np.abs(w) > threshold).astype(np.float32)
            self.masks.append(tf.constant(mask))
            k.assign(w * mask)
        print(f'  pruning: target sparsity this epoch = {sparsity:.2f}')

    def on_train_batch_end(self, batch, logs=None):
        for k, m in zip(self.kernels, self.masks):
            k.assign(k * m)

    def on_train_end(self, logs=None):
        total = sum(int(tf.size(k)) for k in self.kernels)
        zeros = sum(int(tf.reduce_sum(tf.cast(k == 0, tf.int32))) for k in self.kernels)
        print(f'Final sparsity: {zeros / total:.2%} ({zeros}/{total} weights are zero)')


print('=== Pruning + fine-tuning student ===')
student.compile(loss='categorical_crossentropy',
                optimizer=Adam(learning_rate=LEARNING_RATE / 5), metrics=['accuracy'])
# keep EI's other callbacks, replace the progress logger with one for PRUNE_EPOCHS
callbacks = [c for c in callbacks if type(c).__name__ != 'BatchLoggerCallback']
callbacks.append(BatchLoggerCallback(BATCH_SIZE, train_sample_count, epochs=PRUNE_EPOCHS,
                                     ensure_determinism=ENSURE_DETERMINISM))
# note: no KeepBest here, the final epoch is the one with the full target sparsity
callbacks.append(MagnitudePruning(student, TARGET_SPARSITY, ramp_epochs=int(PRUNE_EPOCHS * 0.7)))
student.fit(train_dataset, epochs=PRUNE_EPOCHS, validation_data=validation_dataset,
            verbose=2, callbacks=callbacks)

_, pruned_acc = student.evaluate(validation_dataset, verbose=0)
print('================ SUMMARY ================')
print(f'Teacher:            {teacher_acc:.4f}')
print(f'Distilled student:  {distilled_acc:.4f}')
print(f'Pruned student:     {pruned_acc:.4f}')

# Edge Impulse saves and quantizes the variable called `model`
model = student

# write the student to the file Edge Impulse loads as "best model"
for c in ei_checkpoints:
    if getattr(c, 'save_weights_only', False):
        student.save_weights(c.filepath)
    else:
        student.save(c.filepath)
    print('Saved student to', c.filepath)

disable_per_channel_quantization = False
